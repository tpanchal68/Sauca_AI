# src/app_datascience/library/unsupervised/pattern_mining/association_rules.py

import pandas as pd
import numpy as np
import os
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

from src.app_datascience.library.wrappers.base_uns_wrapper import BaseUnsupervisedWrapper

# Metadata for engine registry and UI documentation
metadata = {
    "name": "Market Basket Analysis",
    "family": "Pattern Mining",
    "description": "Frequent itemset generation and association rule discovery (Support, Confidence, Lift) using the Apriori algorithm.",
}


class AssociationRulesWrapper(BaseUnsupervisedWrapper):
    """
    Standardized Pattern Mining engine for discovering Association Rules.

    This wrapper identifies relationships between binary features (e.g., test failures,
    error codes) using metrics like Support, Confidence, and Lift. It is
    designed to help root-cause excursions by finding which events happen together.
    """

    def __init__(self):
        """
        Initializes the association rules wrapper.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "frequent_itemsets"
        self.results_df = None

    def _get_registry(self, rs: int):
        """
        Registry of supported mining algorithms.

        Returns:
            dict: Mapping of algorithm names to mlxtend functions.
        """
        return {"apriori": apriori, "fpgrowth": fpgrowth}

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Standardized execution pipeline for association rule mining.

        Workflow:
        1. Setup logging and run directories.
        2. Clean and binarize data into a boolean matrix.
        3. Execute FP-Growth for high-performance itemset generation.
        4. Derive association rules based on Lift and Confidence thresholds.
        5. Serialize frozensets to lists for JSON compatibility.

        Args:
            payload (dict): Run configuration (min_support, metric, thresholds).
            df (pd.DataFrame, optional): Input transaction-style data.

        Returns:
            dict: Evaluation results containing top rules and execution metrics.
        """
        # 1. Initialize centralized paths
        self._setup_run_directories(payload)

        # 2. Extract specific parameters
        features = payload.get("features", [])
        min_support = payload.get("min_support", 0.05)
        metric = payload.get("metric", "lift")
        min_threshold = payload.get("min_threshold", 1.0)

        # 3. Data Preparation
        if df is None:
            from src.db_crud.cache_crud import load_cached_dataframe

            df = load_cached_dataframe(payload.get("table_name"))

        X, _ = self.prepare_model_data(df, None, features)
        self.feature_names = X.columns.tolist()

        # 4. Frequent Itemset Generation (Requires Boolean Input)
        X_bool = X.astype(bool)

        with self.timer.record("final_training"):
            # FP-Growth is used here for better performance on large hardware datasets
            frequent_itemsets = fpgrowth(X_bool, min_support=min_support, use_colnames=True)

            if frequent_itemsets.empty:
                return {"status": "Error", "message": "No frequent itemsets found."}

            # 5. Rule Discovery
            self.results_df = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
            self.is_fitted = True

        # 6. JSON Serialization Fix
        if self.results_df is not None and not self.results_df.empty:
            processed_df = self.results_df.copy()
            for col in ["antecedents", "consequents"]:
                if col in processed_df.columns:
                    processed_df[col] = processed_df[col].apply(lambda x: list(x))

            top_rules_list = processed_df.head(50).to_dict(orient="records")
        else:
            top_rules_list = []

        # 7. Specialized Evaluation
        eval_res = self.evaluate(X_bool)
        eval_res["rules_count"] = len(self.results_df) if self.results_df is not None else 0
        eval_res["top_rules"] = top_rules_list
        eval_res["execution_metrics"] = self.timer.get_report()

        # 8. Save artifacts to the specific model run directory
        self.save_model(eval_res)

        return eval_res

    def evaluate(self, X: pd.DataFrame) -> dict:
        """
        Calculates metrics specific to pattern mining (Rule Count, Avg Lift, Avg Confidence).

        Args:
            X (pd.DataFrame): The boolean input dataframe.

        Returns:
            dict: Summary metrics for the generated ruleset.
        """
        res = {"status": "Success", "engine": self.engine, "rule_count": 0, "avg_lift": 0.0, "avg_confidence": 0.0}

        if self.results_df is not None and not self.results_df.empty:
            res["rule_count"] = len(self.results_df)
            res["avg_lift"] = float(self.results_df["lift"].mean())
            res["avg_confidence"] = float(self.results_df["confidence"].mean())

        return res
