# src/app_datascience/library/diagnostics/performance/model_auditor.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, silhouette_samples
from src.app_datascience.library.diagnostics.visual_utils import VisualUtils


class ModelAuditor:
    """
    Diagnostic tool to audit model health with UI-optimized dark-theme plots[cite: 9].

    This class provides a suite of visualization methods to evaluate model performance
    across regression, classification, clustering, dimensionality reduction,
    time-series, and anomaly detection tasks[cite: 9].
    """

    def __init__(self, wrapper):
        """
        Initializes the ModelAuditor with a model wrapper[cite: 9].

        Args:
            wrapper (BaseWrapper): The Śauca.AI wrapper containing the fitted
                model and prediction logic[cite: 9].
        """
        self.wrapper = wrapper

    def check_residuals(self, X, y):
        """
        Regression Diagnostic: Generates a residual plot[cite: 9].

        Visualizes predicted values against residuals to check for heteroscedasticity
        and model bias[cite: 9].

        Args:
            X (pd.DataFrame or np.array): Input features for prediction[cite: 9].
            y (pd.Series or np.array): True target values[cite: 9].

        Returns:
            str: Base64 encoded string of the residual plot[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        preds = self.wrapper.predict(X)
        residuals = y - preds

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(preds, residuals, alpha=0.6, color="#60a5fa")
        ax.axhline(0, color="#ef4444", linestyle="--")
        ax.set_title("Residual Plot: Heteroscedasticity Check")
        ax.set_xlabel("Predicted Values")
        ax.set_ylabel("Residuals")

        return VisualUtils.save_to_base64()

    def check_misclassifications(self, X, y):
        """
        Classification Diagnostic: Generates a confusion matrix[cite: 9].

        Provides a visual audit of true vs. predicted classes using the
        'magma' color map[cite: 9].

        Args:
            X (pd.DataFrame or np.array): Input features for prediction[cite: 9].
            y (pd.Series or np.array): True class labels[cite: 9].

        Returns:
            str: Base64 encoded string of the confusion matrix plot[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        preds = self.wrapper.predict(X)
        cm = confusion_matrix(y, preds)

        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, cmap="magma", colorbar=False)

        ax.set_title("Confusion Matrix Audit")
        return VisualUtils.save_to_base64()

    def check_cluster_quality(self, X, labels):
        """
        Unsupervised Diagnostic: Generates a Silhouette Plot[cite: 9].

        Analyzes the separation and cohesion of clusters. Higher average
        silhouette scores indicate better-defined clusters[cite: 9].

        Args:
            X (np.array): Feature data used for clustering[cite: 9].
            labels (np.array): Cluster labels assigned by the model[cite: 9].

        Returns:
            str: Base64 encoded string of the silhouette plot, or None if failed[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        try:
            n_clusters = len(np.unique(labels))
            silhouette_vals = silhouette_samples(X, labels)

            fig, ax = plt.subplots(figsize=(10, 6))
            y_lower = 10

            for i in range(n_clusters):
                cluster_vals = silhouette_vals[labels == i]
                cluster_vals.sort()

                size_cluster_i = cluster_vals.shape[0]
                y_upper = y_lower + size_cluster_i

                color = plt.cm.nipy_spectral(float(i) / n_clusters)
                ax.fill_betweenx(
                    np.arange(y_lower, y_upper), 0, cluster_vals, facecolor=color, edgecolor=color, alpha=0.7
                )

                ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
                y_lower = y_upper + 10

            ax.set_title("Silhouette Analysis for Clustering Quality")
            avg_score = np.mean(silhouette_vals)
            ax.axvline(x=avg_score, color="red", linestyle="--")

            return VisualUtils.save_to_base64()
        except Exception:
            return None

    def check_variance_explained(self, model):
        """
        Dimensionality Diagnostic: Generates a Scree Plot[cite: 9].

        Plots individual and cumulative explained variance ratios to determine
        information retention in principal components[cite: 9].

        Args:
            model: A fitted model instance that has the `explained_variance_ratio_`
                attribute (e.g., PCA)[cite: 9].

        Returns:
            str: Base64 encoded string of the scree plot, or None if attribute is missing[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        if not hasattr(model, "explained_variance_ratio_"):
            return None

        exp_var = model.explained_variance_ratio_
        cum_var = np.cumsum(exp_var)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(
            range(1, len(exp_var) + 1), exp_var, alpha=0.5, align="center", label="Individual Variance", color="#60a5fa"
        )
        ax.step(range(1, len(cum_var) + 1), cum_var, where="mid", label="Cumulative Variance", color="#ef4444")

        ax.set_ylabel("Explained Variance Ratio")
        ax.set_xlabel("Principal Components")
        ax.set_title("Scree Plot: Information Retention")
        ax.legend(loc="best")

        return VisualUtils.save_to_base64()

    def check_projection_separation(self, transformed_data):
        """
        Dimensionality Diagnostic: Visualizes data in 2D reduced space[cite: 9].

        Args:
            transformed_data (np.array): Data transformed into reduced components[cite: 9].

        Returns:
            str: Base64 encoded string of the 2D scatter plot, or None if components < 2[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        if transformed_data is None or transformed_data.shape[1] < 2:
            return None

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            x=transformed_data[:, 0], y=transformed_data[:, 1], alpha=0.7, color="#00d1ff", edgecolor="w", s=30, ax=ax
        )

        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_title("2D Projection: Data Distribution")

        return VisualUtils.save_to_base64()

    def check_anomaly_boundaries(self, X, model):
        """
        Anomaly Diagnostic: Visualizes the decision frontier[cite: 9].

        Plots the model's classification boundaries for inliers and outliers[cite: 9].

        Args:
            X (np.array): Feature data (typically reduced to 2 dimensions)[cite: 9].
            model: Fitted anomaly detection model[cite: 9].

        Returns:
            str: Base64 encoded string of the decision boundary plot[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            disp = DecisionBoundaryDisplay.from_estimator(
                model, X, response_method="predict", alpha=0.3, ax=ax, cmap="RdBu"
            )
            scatter = ax.scatter(X[:, 0], X[:, 1], c=model.predict(X), cmap="coolwarm", edgecolors="k", s=20)
            handles, labels = scatter.legend_elements()
            label_map = {"-1": "Outlier (Anomaly)", "1": "Inlier (Normal)"}
            clean_labels = [label_map.get(l.strip("$\\mathdefault{}"), "Unknown") for l in labels]

            disp.ax_.legend(handles, clean_labels, loc="upper right", title="Detections")
            disp.ax_.set_title("Anomaly Decision Frontier")
            return VisualUtils.save_to_base64()
        except Exception:
            return None

    def check_ts_forecast(self, y_true: pd.Series, y_pred: np.array):
        """
        Time Series Diagnostic: Generates Forecast vs Actual chart[cite: 9].

        Args:
            y_true (pd.Series): The actual historical values with time index[cite: 9].
            y_pred (np.array): The forecasted values corresponding to y_true[cite: 9].

        Returns:
            str: Base64 encoded string of the line chart[cite: 9].
        """
        VisualUtils.apply_dark_theme()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(y_true.index, y_true.values, label="Actual", marker="o", color="#60a5fa", linewidth=2)
        ax.plot(y_true.index, y_pred, label="Forecast", linestyle="--", marker="s", color="#f97316", linewidth=2)

        ax.set_title("Time Series Forecast: Actual vs. Predicted")
        ax.set_xlabel("Time Index")
        ax.set_ylabel("Target Value")
        ax.legend()
        ax.grid(True, alpha=0.2)

        return VisualUtils.save_to_base64()

    def check_learning_convergence(self, history: dict):
        """
        Anomaly Diagnostic: Generates an Epoch vs. Loss plot[cite: 9].

        Allows users to verify if the model (e.g., Autoencoder) converged
        during training[cite: 9].

        Args:
            history (dict): Dictionary containing 'LOSS' and optionally 'VAL_LOSS'[cite: 9].

        Returns:
            str: Base64 encoded string of the convergence plot[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        if not history or "LOSS" not in history:
            return None

        fig, ax = plt.subplots(figsize=(8, 5))
        epochs = range(1, len(history["LOSS"]) + 1)

        # Plot Training Loss
        ax.plot(epochs, history["LOSS"], label="Training Loss", color="#60a5fa", linewidth=2)

        # Plot Validation Loss if available
        if "VAL_LOSS" in history:
            ax.plot(epochs, history["VAL_LOSS"], label="Validation Loss", color="#ef4444", linestyle="--", linewidth=2)

        ax.set_title("Model Learning Convergence")
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Mean Squared Error (MSE)")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.1)

        return VisualUtils.save_to_base64()

    def check_latent_space(self, latent_coords, y_pred):
        """
        Adaptive Diagnostic: Visualizes 2D or 3D latent space[cite: 9].

        Color codes points based on predictions (Green for Inliers, Red for Outliers)[cite: 9].

        Args:
            latent_coords (np.array): Coordinates in latent space (2D or 3D)[cite: 9].
            y_pred (np.array): Predicted labels for color mapping[cite: 9].

        Returns:
            str: Base64 encoded string of the latent space visualization[cite: 9].
        """
        VisualUtils.apply_dark_theme()
        dims = latent_coords.shape[1]

        # Color mapping: Green for Inliers (1), Red for Outliers (-1)
        colors = ["#10b981" if p == 1 else "#ef4444" for p in y_pred]

        if dims == 3:
            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(
                latent_coords[:, 0],
                latent_coords[:, 1],
                latent_coords[:, 2],
                c=colors,
                alpha=0.6,
                s=30,
                edgecolors="w",
                linewidth=0.5,
            )
            ax.set_zlabel("Latent Dim 3")
            for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
                pane.set_facecolor("#0f172a")
        else:
            # Fallback to 2D
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.scatter(
                latent_coords[:, 0], latent_coords[:, 1], c=colors, alpha=0.6, s=50, edgecolors="w", linewidth=0.5
            )
            ax.grid(True, alpha=0.05)

        ax.set_title(f"Encoded Latent Space ({dims}D Topology)")
        ax.set_xlabel("Latent Dim 1")
        ax.set_ylabel("Latent Dim 2")

        return VisualUtils.save_to_base64()

    def detect_leakage(self, train_df, test_df):
        """
        Checks for data leakage between training and testing sets[cite: 9].

        Args:
            train_df (pd.DataFrame): The training dataset[cite: 9].
            test_df (pd.DataFrame): The testing dataset[cite: 9].

        Returns:
            bool: True if there is an intersection between rows, False otherwise[cite: 9].
        """
        overlap = pd.merge(train_df, test_df, how="inner")
        return len(overlap) > 0
