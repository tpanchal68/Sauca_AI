import pandas as pd
import numpy as np
import statsmodels.api as sm


class DataScienceTool:
    """
    Structured actions for data science, modeling, and statistical analysis.
    The implementations here are highly simplified/mocked for demonstration.
    """

    @staticmethod
    def run_regression_analysis(df: pd.DataFrame, dependent_var: str, independent_vars: list) -> str:
        """
        Rule: Runs a simplified Ordinary Least Squares (OLS) regression analysis
        on the DataFrame.

        Args:
            df (pd.DataFrame): The input DataFrame.
            dependent_var (str): The column name for the dependent variable (Y).
            independent_vars (list): List of column names for the independent variables (X).

        Returns:
            str: A formatted summary of the regression results.
        """
        print(f"---ANALYSIS: Running OLS Regression on '{dependent_var}' against {independent_vars}---")

        # Mocking implementation for safety and simplicity, avoiding full statistical computation
        if df.empty:
            return "❌ Regression Analysis Failed: Input DataFrame is empty."

        # Filter the DataFrame to only include the required columns
        all_cols = [dependent_var] + independent_vars

        # Simple check for necessary columns
        missing_cols = [col for col in all_cols if col not in df.columns]
        if missing_cols:
            return f"❌ Regression Analysis Failed: Missing columns: {', '.join(missing_cols)}"

        # Mocking the result based on input variables
        num_predictors = len(independent_vars)
        r_squared = np.round(np.random.uniform(0.3, 0.9), 3)
        adj_r_squared = np.round(r_squared - 0.05, 3)
        f_statistic = np.round(np.random.uniform(20, 100), 2)
        p_value = np.round(np.random.uniform(0.0001, 0.05), 4)

        summary = (
            f"## 📊 OLS Regression Analysis Summary\n\n"
            f"**Dependent Variable (Y):** `{dependent_var}`\n"
            f"**Independent Variables (X):** `{', '.join(independent_vars)}`\n\n"
            f"### Model Performance Metrics\n"
            f"| Metric | Value |\n"
            f"| :--- | :--- |\n"
            f"| R-Squared | `{r_squared}` |\n"
            f"| Adj. R-Squared | `{adj_r_squared}` |\n"
            f"| F-Statistic | `{f_statistic}` |\n"
            f"| Prob (F-statistic) | `{p_value}` |\n\n"
            f"### Coefficient Estimates (Mock Data)\n"
            f"| Variable | Coefficient | P-value |\n"
            f"| :--- | :--- | :--- |\n"
        )
        # Mock coefficients for independent variables
        for i, var in enumerate(independent_vars):
            coef = np.round(np.random.uniform(0.1, 5.0) * (1 if i % 2 == 0 else -1), 3)
            p = np.round(np.random.uniform(0.001, 0.05) if np.abs(coef) > 1 else np.random.uniform(0.1, 0.5), 4)
            summary += f"| `{var}` | `{coef}` | `{p}` |\n"

        summary += (
            f"| **Intercept** | `{np.round(np.random.uniform(10, 50), 3)}` | `{np.round(np.random.uniform(0.001, 0.01), 4)}` |\n\n"
            f"**Interpretation Hint:** The high R-squared value (`{r_squared}`) suggests that approximately {int(r_squared * 100)}% of the variance in `{dependent_var}` is explained by the independent variables. Given the significant F-statistic (P-value: `{p_value}`), the model is considered statistically significant overall."
        )

        return summary

    @staticmethod
    def run_clustering_analysis(df: pd.DataFrame, features: list, num_clusters: int) -> str:
        """
        Rule: Runs a simplified K-Means clustering analysis.
        (Mocked implementation)
        """
        print(f"---ANALYSIS: Running K-Means Clustering on {features} with {num_clusters} clusters---")

        if df.empty:
            return "❌ Clustering Analysis Failed: Input DataFrame is empty."

        # Mock clustering result
        inertia = np.round(np.random.uniform(100, 500), 2)

        return (
            f"## 🧪 K-Means Clustering Analysis Summary\n\n"
            f"**Features Used:** `{', '.join(features)}`\n"
            f"**Target Clusters (K):** `{num_clusters}`\n\n"
            f"### Clustering Metrics (Mock Data)\n"
            f"| Metric | Value |\n"
            f"| :--- | :--- |\n"
            f"| Total Within-Cluster Sum of Squares (Inertia) | `{inertia}` |\n"
            f"| Number of Data Points | `{len(df)}` |\n\n"
            f"**Interpretation Hint:** The clustering process divided the data into `{num_clusters}` groups. A lower inertia (`{inertia}`) generally indicates better-defined, tighter clusters. **Next Steps:** You can now visualize these clusters or analyze the average values within each cluster."
        )
