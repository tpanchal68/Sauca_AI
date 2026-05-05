"""
Visualization Utilities (VisualUtils)

This module provides static helper methods to standardize the look and feel 
of diagnostic plots within the Śauca.AI framework. It ensures consistent 
theming and handles the conversion of Matplotlib figures to base64 strings 
for frontend injection.
"""

import matplotlib.pyplot as plt
import io
import base64


class VisualUtils:
    """
    Utility class for plot aesthetics and image serialization.
    """

    @staticmethod
    def apply_dark_theme():
        """
        Standardizes plot aesthetics for the dark-themed Expert Workbench.

        Updates global Matplotlib rcParams to match the dashboard's specific 
        HEX color palette (#111827) for a cohesive user experience.
        """
        plt.style.use("dark_background")
        plt.rcParams.update(
            {
                "figure.facecolor": "#111827",  # Matches dashboard background[cite: 11]
                "axes.facecolor": "#111827",
                "axes.edgecolor": "#475569",
                "grid.color": "#1e293b",
                "text.color": "#cbd5e1",
                "axes.labelcolor": "#94a3b8",
                "xtick.color": "#94a3b8",
                "ytick.color": "#94a3b8",
                "font.size": 10,
            }
        )

    @staticmethod
    def save_to_base64():
        """
        Converts the current Matplotlib figure to a base64 string[cite: 11].

        This allows the backend to serve diagnostic images (like SHAP plots 
        or confusion matrices) directly within HTML templates without 
        saving temporary files to disk[cite: 11].

        Returns:
            str: A base64-encoded string representing the PNG image[cite: 11].
        """
        buf = io.BytesIO()
        # Explicit facecolor prevents white borders during conversion[cite: 11]
        plt.savefig(buf, format="png", bbox_inches="tight", facecolor="#111827")
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
