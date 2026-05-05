"""
Exploratory Visualizer (ExploratoryVisualizer)

This module provides high-level plotting functions to assist in data discovery.
It utilizes Seaborn and Matplotlib to generate UI-optimized visualizations
that highlight feature relationships and data patterns.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from src.app_datascience.library.diagnostics.visual_utils import VisualUtils


class ExploratoryVisualizer:
    """
    Standardized tool for generating EDA plots within the Śauca.AI framework.

    This class handles the creation of complex statistical charts, ensuring
    they adhere to the platform's visual standards through the use of
    VisualUtils.
    """

    def __init__(self, df):
        """
        Initializes the visualizer with a dataset.

        Args:
            df (pd.DataFrame): The dataset to be used for generating plots.
        """
        self.df = df

    def plot_correlation_heatmap(self):
        """
        Generates a numerical correlation heatmap.

        Automatically filters for numeric data types, calculates the Pearson
        correlation matrix, and renders a 'coolwarm' heatmap styled for
        dark-themed environments.

        Returns:
            str: A base64-encoded string representing the heatmap PNG image.
        """
        # Apply platform-standard dark theme before plotting
        VisualUtils.apply_dark_theme()

        plt.figure(figsize=(10, 8))

        # Isolate numeric columns to prevent heatmap calculation errors
        numeric_df = self.df.select_dtypes(include=["number"])

        # Generate the heatmap with annotations and formatted values
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", cbar=False)

        plt.title("Feature Correlation Matrix")

        # Convert to base64 for direct dashboard injection
        return VisualUtils.save_to_base64()
