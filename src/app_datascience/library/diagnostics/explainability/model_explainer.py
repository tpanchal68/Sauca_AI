# src/app_datascience/library/diagnostics/explainability/model_explainer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from scipy import stats
from src.app_datascience.library.diagnostics.visual_utils import VisualUtils

try:
    import lime
    import lime.lime_tabular
except ImportError:
    lime = None


class ModelExplainer:
    """
    Standardized Diagnostic tool for model interpretability (XAI).

    This engine provides a unified interface for global and local model explanations,
    supporting supervised learning, unsupervised dimensionality reduction, and
    time-series forecasting models. It is robust against meta-estimators
    like VotingClassifiers and handles models lacking standard probability methods.
    """

    def __init__(self, model_wrapper=None):
        """
        Initializes the ModelExplainer with a model wrapper.

        Args:
            model_wrapper (BaseWrapper, optional): The Śauca.AI wrapper containing
                the fitted model and metadata.
        """
        self.model_wrapper = model_wrapper
        self.model = getattr(model_wrapper, "model", None) if model_wrapper else None

    def perform_hypothesis_testing(self, df: pd.DataFrame, target_col: str) -> list:
        """
        Hybrid Statistical Engine for data validation.

        Performs different statistical tests based on the task:
        - Supervised: Correlation/Association tests (ANOVA, Pearson, or Chi-Square).
        - Unsupervised: Distributional significance (Normality or Uniformity).

        Args:
            df (pd.DataFrame): The dataset to analyze.
            target_col (str): The name of the target column. If None or invalid,
                switches to unsupervised mode.

        Returns:
            list: A list of dictionaries containing features and their calculated
                p-values, sorted by significance.
        """
        stats_validation = []

        # Check if we are in Unsupervised mode (no target)
        is_unsupervised = target_col is None or target_col == "None" or target_col not in df.columns

        if is_unsupervised:
            features = df.columns.tolist()
            target_series = None
            is_classification = False
        else:
            target_series = df[target_col].dropna()
            target_is_numeric = pd.api.types.is_numeric_dtype(target_series)
            unique_targets = target_series.unique()
            is_classification = not target_is_numeric or len(unique_targets) < 10
            features = [col for col in df.columns if col != target_col]

        for col in features:
            try:
                p_val = 1.0
                feature_data = df[col].dropna()
                if feature_data.empty:
                    continue

                feature_is_numeric = pd.api.types.is_numeric_dtype(feature_data)

                # --- CASE A: UNSUPERVISED / NO TARGET ---
                if is_unsupervised:
                    if feature_is_numeric and len(feature_data) >= 8:
                        # Test for Normality (D'Agostino's K^2)
                        # Low p-value means non-normal (potentially high information/outliers)
                        _, p_val = stats.normaltest(feature_data)
                    else:
                        # Test for Uniformity (Chi-square Goodness of Fit)
                        counts = feature_data.value_counts()
                        _, p_val = stats.chisquare(counts)

                # --- CASE B: SUPERVISED ---
                else:
                    if is_classification and feature_is_numeric:
                        groups = [
                            df[df[target_col] == t][col].dropna()
                            for t in target_series.unique()
                            if len(df[df[target_col] == t]) > 0
                        ]
                        if len(groups) == 2:
                            _, p_val = stats.ttest_ind(groups[0], groups[1], nan_policy="omit")
                        elif len(groups) > 2:
                            _, p_val = stats.f_oneway(*groups)

                    elif not is_classification and feature_is_numeric:
                        clean_df = df[[col, target_col]].dropna()
                        if len(clean_df) > 1:
                            _, p_val = stats.pearsonr(clean_df[col], clean_df[target_col])

                    else:
                        contingency_table = pd.crosstab(df[col], df[target_col])
                        if contingency_table.size > 1:
                            _, p_val, _, _ = stats.chi2_contingency(contingency_table)

                stats_validation.append(
                    {"feature": col, "p_value": float(p_val) if not (np.isnan(p_val) or np.isinf(p_val)) else 1.0}
                )
            except Exception:
                stats_validation.append({"feature": col, "p_value": 1.0})

        return sorted(stats_validation, key=lambda x: x["p_value"])

    def explain_global(self, X: pd.DataFrame):
        """
        Generates global feature importance or component loadings.

        Uses SHAP for predictive models and variance/loading analysis for
        dimensionality reduction models. Includes a specialized
        adapter for time-series compatibility.

        Args:
            X (pd.DataFrame): The feature set used for explanation.

        Returns:
            dict: Dictionary containing SHAP values, a base64-encoded summary plot,
                and fallback importance if SHAP fails.
        """
        VisualUtils.apply_dark_theme()

        # --- 1. Specialized Logic for Dimensionality Reduction ---
        if hasattr(self.model, "components_"):
            try:
                loadings = np.abs(self.model.components_)
                if hasattr(self.model, "explained_variance_ratio_"):
                    weights = self.model.explained_variance_ratio_
                    importance = np.dot(weights, loadings)
                else:
                    importance = np.mean(loadings, axis=0)

                norm_imp = importance / np.sum(importance) if np.sum(importance) > 0 else importance
                return {"values": None, "plot": None, "fallback_importance": dict(zip(X.columns, norm_imp.tolist()))}
            except Exception as e:
                print(f"Dimensionality Loadings Error: {e}")
                return self._fallback_importance(X)

        # --- 2. Standard SHAP Logic (Classification / Regression / Time Series) ---
        try:
            # THE ADAPTER: Forces SHAP data into the 'X' keyword argument
            def shap_predict_adapter(data):
                # 1. Create DataFrame with columns that SHAP is perturbing
                df_tmp = pd.DataFrame(data, columns=X.columns)

                # 2. Reset index to prevent any temporal alignment issues
                df_tmp = df_tmp.reset_index(drop=True)

                if self.model_wrapper is not None:
                    return self.model_wrapper.predict(df_tmp)

                # FALLBACK: If wrapper is missing, use length directly for ARIMA
                n_periods = int(len(df_tmp))
                return self.model.predict(n_periods=n_periods)

            wrapper_task = getattr(self.model_wrapper, "task", "").lower()
            wrapper_engine = getattr(self.model_wrapper, "engine", "").lower()
            is_ts = (wrapper_task == "timeseries") or ("arima" in wrapper_engine)

            # Background data for SHAP
            bg_data = shap.sample(X, 50) if len(X) > 50 else X

            # 2. EXPLAINER SELECTION
            if is_ts:
                # KernelExplainer is more stable for custom adapter functions
                model_fn = shap_predict_adapter
                explainer = shap.KernelExplainer(model_fn, bg_data)
                eval_data = shap.sample(X, 20) if len(X) > 20 else X
                shap_values = explainer.shap_values(eval_data)
            else:
                model_fn = self.model.predict_proba if hasattr(self.model, "predict_proba") else self.model.predict
                explainer = shap.Explainer(model_fn, bg_data)
                eval_data = shap.sample(X, 100) if len(X) > 100 else X
                shap_values = explainer(eval_data)

            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, eval_data, show=False)

            # 2. Data Conversion: Handle different output types from Kernel vs Standard explainers
            if isinstance(shap_values, list):
                vals_to_save = np.array(shap_values[0]) if len(shap_values) > 0 else np.array([])
            elif hasattr(shap_values, "values"):
                vals_to_save = shap_values.values
            else:
                vals_to_save = shap_values

            return {
                "values": vals_to_save.tolist() if hasattr(vals_to_save, "tolist") else vals_to_save,
                "plot": VisualUtils.save_to_base64(),
            }

        except Exception as e:
            print("SHAP Explanation Error: {}".format(e))
            return self._fallback_importance(X)

    def _fallback_importance(self, X):
        """
        Aggregates feature importance from internal model attributes.

        Args:
            X (pd.DataFrame): Feature set to map importance values to column names.

        Returns:
            dict: Dictionary containing a fallback_importance mapping.
        """
        importances = None

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_).flatten()
        elif hasattr(self.model, "estimators_"):
            valid_imps = []
            for est in self.model.estimators_:
                if hasattr(est, "feature_importances_"):
                    valid_imps.append(est.feature_importances_)
                elif hasattr(est, "coef_"):
                    valid_imps.append(np.abs(est.coef_).flatten())
            if valid_imps:
                importances = np.mean(valid_imps, axis=0)

        if importances is not None:
            norm_imp = importances / np.sum(importances)
            return {"values": None, "plot": None, "fallback_importance": dict(zip(X.columns, norm_imp.tolist()))}

        return {"values": None, "plot": None}

    def explain_local(self, instance: pd.Series, X_train: pd.DataFrame):
        """
        Generates a local instance explanation using LIME.

        Args:
            instance (pd.Series): The specific data point to explain.
            X_train (pd.DataFrame): The training distribution for LIME background.

        Returns:
            dict: Dictionary with status or a base64 HTML plot of the explanation.
        """
        if lime is None:
            return {"status": "Error", "message": "LIME not installed"}
        try:
            explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=np.array(X_train),
                feature_names=X_train.columns.tolist(),
                mode=getattr(self.model_wrapper, "task", "classification"),
                verbose=False,
            )
            predict_fn = self.model.predict_proba if hasattr(self.model, "predict_proba") else self.model.predict
            exp = explainer.explain_instance(instance.values, predict_fn)
            return {"plot": exp.as_html()}
        except Exception as e:
            return {"status": "Error", "message": str(e)}
