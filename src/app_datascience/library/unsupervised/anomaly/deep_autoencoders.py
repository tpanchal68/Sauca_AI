import numpy as np
import pandas as pd
import tensorflow as tf
from datetime import datetime
from looseversion import LooseVersion
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras import regularizers, optimizers
from tensorflow.keras import backend as K

from src.app_datascience.library.wrappers.base_ae_wrapper import BaseAutoencoderWrapper


class DeepAutoencoderWrapper(BaseAutoencoderWrapper):
    """
    Standardized Deep Autoencoder wrapper for unsupervised anomaly detection.

    This class implements a symmetrical neural network that learns a compressed
    representation of input data and identifies anomalies based on reconstruction
    error thresholds.
    """

    def __init__(self, model_type="standard", **kwargs):
        """
        Initializes the Deep Autoencoder with specific architectural and training parameters.

        Args:
            model_type (str): The specific engine subtype identifier.
            **kwargs: Configuration dictionary containing:
                - activation_function (str): Activation for hidden layers (default: 'silu').
                - machine_type (str): Hardware target, affects optimizer selection.
                - early_stopping_min_delta (float): Sensitivity for early stopping.
                - early_stopping_patience (int): Epochs to wait before stopping.
                - dropout_percentage (float): Fraction of units to drop.
                - learning_rate (float): Step size for the Adam optimizer.
                - reduction_modulo (int): Step size for neuron reduction logic.
                - sigma_multiplier (float): Multiplier for the 3-Sigma threshold.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = f"ae_{model_type.lower()}"

        # Configuration
        self.activation_function = kwargs.get("activation_function", "silu")
        self.machine_type = kwargs.get("machine_type", "mac")
        self.early_stopping_min_delta = kwargs.get("early_stopping_min_delta", 0.0001)
        self.early_stopping_patience = kwargs.get("early_stopping_patience", 25)
        self.dropout_percentage = kwargs.get("dropout_percentage", 0.1)
        self.learning_rate = kwargs.get("learning_rate", 0.001)
        self.reduction_modulo = kwargs.get("reduction_modulo", 2)

        # 3-Sigma threshold multiplier
        self.sigma_multiplier = kwargs.get("sigma_multiplier", 3.0)

        self.model = None
        self.error_threshold = None
        self.training_history = None

    def _get_registry(self, payload=None):
        """
        Satisfies the BaseUnsupervisedWrapper requirement for model registration.

        Returns:
            dict: Empty dictionary as this wrapper uses a dynamic Sequential builder.
        """
        return {}

    def predict(self, X: pd.DataFrame):
        """
        Performs anomaly detection using a statistical threshold on Log-MSE.

        Args:
            X (pd.DataFrame): Input features for prediction.

        Returns:
            np.ndarray: Binary array where -1 indicates an anomaly and 1 indicates normal.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        X_scaled = self.scaler.transform(X[self.feature_names]) if self.scaler else X[self.feature_names]
        X_reconstructed = self.model.predict(X_scaled, verbose=0)

        # 1. Calculate MSE
        mse = np.mean(np.square(X_scaled - X_reconstructed), axis=1)

        # 2. Log-scale before thresholding for variance stability
        log_mse = np.log10(mse + 1e-12)

        # 3. 3-Sigma Calculation (Mean + 3 * Std)
        mean_error = np.mean(log_mse)
        std_error = np.std(log_mse)
        raw_threshold = mean_error + (self.sigma_multiplier * std_error)

        # 4. Store threshold for reporting
        self.error_threshold = round(float(raw_threshold), 8)

        # Classification based on threshold
        return np.where(log_mse > self.error_threshold, -1, 1)

    def _build_model(self, input_dim):
        """
        Builds a symmetrical deep autoencoder architecture with regularized layers.

        Args:
            input_dim (int): Number of features in the input space.
        """
        print(f"Autoencoder build_model (input_dim: {input_dim})")
        K.clear_session()
        autoencoder = Sequential()
        autoencoder.add(Input(shape=(input_dim,)))

        encoder_neuron = list(range(self.latent_dim, input_dim + 1))
        encoder_neuron.sort(reverse=True)

        # Encoder Path
        for n in encoder_neuron:
            if n == input_dim:
                autoencoder.add(
                    Dense(
                        n,
                        activation=self.activation_function,
                        kernel_initializer="glorot_uniform",
                        kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-5),
                        bias_regularizer=regularizers.L2(1e-5),
                        activity_regularizer=regularizers.L2(1e-5),
                    )
                )
            elif n == self.latent_dim or n % self.reduction_modulo == 0:
                autoencoder.add(Dropout(self.dropout_percentage))
                autoencoder.add(
                    Dense(
                        n,
                        activation=self.activation_function,
                        kernel_initializer="glorot_uniform",
                        kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-5),
                        bias_regularizer=regularizers.L2(1e-5),
                        activity_regularizer=regularizers.L2(1e-5),
                    )
                )

        # Decoder Path
        decoder_neurons = encoder_neuron[:-1]
        decoder_neurons.sort()
        for n in decoder_neurons:
            activation = "linear" if n == input_dim else self.activation_function
            if n == input_dim or n % self.reduction_modulo == 0:
                autoencoder.add(Dropout(self.dropout_percentage))
                autoencoder.add(
                    Dense(
                        n,
                        activation=activation,
                        kernel_initializer="glorot_uniform",
                        kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-5),
                        bias_regularizer=regularizers.L2(1e-5),
                        activity_regularizer=regularizers.L2(1e-5),
                    )
                )

        # Optimizer selection
        if self.machine_type == "mac" and LooseVersion(tf.__version__) <= LooseVersion("2.14.0"):
            opt = optimizers.legacy.Adam(learning_rate=self.learning_rate)
        else:
            opt = optimizers.Adam(learning_rate=self.learning_rate)

        autoencoder.compile(optimizer=opt, loss="mse", metrics=["acc"])
        self.model = autoencoder
        return

    def get_latent_representation(self, X_scaled):
        """
        Extracts the values from the bottleneck (latent) layer for visualization.

        Args:
            X_scaled (np.ndarray): Scaled input values.

        Returns:
            pd.DataFrame: DataFrame containing the latent space coordinates.
        """
        if not self.model.built:
            self.model.build((None, len(self.feature_names)))

        _ = self.model(X_scaled[:1])

        # Locate bottleneck layer by matching self.latent_dim
        latent_layer = None
        for layer in self.model.layers:
            if isinstance(layer, Dense) and getattr(layer, "units", None) == self.latent_dim:
                latent_layer = layer
                break

        if latent_layer is None:
            latent_layer = self.model.layers[int(len(self.model.layers) / 2)]

        # Handle Keras 3 functional sub-modeling
        try:
            encoder = tf.keras.Model(inputs=self.model.inputs, outputs=latent_layer.output)
        except Exception:
            encoder = tf.keras.Model(inputs=self.model.input, outputs=latent_layer.output)

        latent_values = encoder.predict(X_scaled, verbose=0)
        cols = [f"LATENT_{i + 1}" for i in range(latent_values.shape[1])]

        return pd.DataFrame(latent_values, columns=cols)

    def compute_detailed_errors(self, X_scaled):
        """
        Calculates per-feature residuals and global MSE for root cause analysis.

        Args:
            X_scaled (np.ndarray): Scaled input values.

        Returns:
            tuple: (Global MSE array, Feature residual DataFrame, Reconstructed DataFrame).
        """
        reconstructed = self.model.predict(X_scaled, verbose=0)

        # Per-feature residuals (useful for diagnostic heatmaps)
        residuals = np.abs(X_scaled - reconstructed)
        residual_df = pd.DataFrame(residuals, columns=self.feature_names)

        # Global MSE
        mse = np.mean(np.power(X_scaled - reconstructed, 2), axis=1)

        return mse, residual_df, pd.DataFrame(reconstructed, columns=self.feature_names)

    def _prepare_inference_extras(self, X_eval):
        """
        Prepares complex metadata payloads for database storage and dashboard plotting.

        Args:
            X_eval (pd.DataFrame): Input features for evaluation.

        Returns:
            pd.DataFrame: Metadata containing reconstruction errors, residuals, and latent space coordinates.
        """
        print(">>> [AE] Preparing Latent Space and Residuals for DB Storage")

        X_scaled = self.scaler.transform(X_eval) if self.scaler else X_eval
        X_values = X_scaled.values if isinstance(X_scaled, pd.DataFrame) else X_scaled

        latent_df = self.get_latent_representation(X_values)
        mse, residual_df, _ = self.compute_detailed_errors(X_values)

        extras = pd.DataFrame(index=X_eval.index)
        extras["reconstruction_error"] = mse
        extras["log_mse"] = np.log10(mse + 1e-12)
        extras["residuals"] = [row.to_dict() for _, row in residual_df.iterrows()]
        extras["latent"] = [row.to_dict() for _, row in latent_df.iterrows()]

        return extras

    def _get_reconstruction_importance(self, X_scaled):
        """
        Estimates feature importance based on each feature's contribution to reconstruction error.

        Args:
            X_scaled (np.ndarray): Scaled input values.

        Returns:
            dict: Mapping of feature names to their normalized error contribution.
        """
        reconstructed = self.model.predict(X_scaled, verbose=0)

        # Calculate Mean Absolute Error per feature
        errors = np.mean(np.abs(X_scaled - reconstructed), axis=0)

        if np.sum(errors) == 0:
            return {feat: 0 for feat in self.feature_names}

        # Normalize contribution
        norm_errors = errors / np.sum(errors)
        return dict(zip(self.feature_names, norm_errors.tolist()))
