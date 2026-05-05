import pandas as pd
import numpy as np
import random
import json
from typing import List


def generate_sample_data(n: int = 1000, filename: str = "sample_data.csv") -> pd.DataFrame:
    """
    Generates a DataFrame with 'n' records containing various data quality issues
    to test all rules in DataCleansingTool, DataTransformationTool, and DataAggregationTool.
    """
    # Set seed for reproducibility
    np.random.seed(42)
    random.seed(42)

    data = {}

    # 1. Basic IDs (testing numeric ops)
    data["TransactionID"] = np.arange(1001, 1001 + n)

    # 2. String Casing & Whitespace (Testing: strip_whitespace, apply_string_case)
    names = ["Alice", "Bob", "Charlie", "David", "Emma", "Frank", "Grace", "Henry"]
    surnames = ["Smith", "Johnson", "Brown", "Lee", "Wilson", "Garcia"]
    customer_names = [f"{random.choice(names)} {random.choice(surnames)}" for _ in range(n)]
    # Mix Casing and add leading/trailing spaces
    customer_names = [
        (f"  {n.upper()}  " if i % 5 == 0 else f" {n.lower()} " if i % 7 == 0 else n.title())
        for i, n in enumerate(customer_names)
    ]
    data["CustomerName"] = customer_names

    # 3. Numeric with Nulls & Outliers (Testing: fill_missing, clip_outliers)
    base_sales = np.random.normal(loc=150.0, scale=40.0, size=n)
    base_sales[np.random.choice(n, int(n * 0.05), replace=False)] = np.nan  # 5% Nulls
    base_sales[np.random.choice(n, 5, replace=False)] = np.random.uniform(5000, 10000, 5)  # High outliers
    data["SalesAmount"] = base_sales

    # 4. Dates in mixed formats (Testing: convert_datetime_format, split_date_column)
    def generate_date(i):
        fmts = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%y", "ISO"]
        date = pd.to_datetime("2023-01-01") + pd.Timedelta(days=i % 730)
        chosen = random.choice(fmts)
        return date.isoformat() if chosen == "ISO" else date.strftime(chosen)

    data["OrderDate"] = [generate_date(i) for i in range(n)]

    # 5. Noise (Testing: remove_noise)
    descriptions = [
        "Standard item.",
        "<b>Featured</b> product!!",
        "Ref: #12345 price $99",
        "  Extra   Spaces  ",
        "<div>Sale</div>",
    ]
    data["Noisy_Description"] = [random.choice(descriptions) for _ in range(n)]

    # 6. Precision (Testing: set_precision_point)
    data["Precise_Metric"] = np.random.uniform(0, 1, n) * 1.123456789

    # 7. Nested JSON (Testing: normalize_json_column)
    def gen_json(i):
        if i % 20 == 0:
            return np.nan
        return json.dumps(
            {"meta": {"ip": f"192.168.1.{i % 255}", "version": 1.1}, "auth": random.choice(["Admin", "User", "Guest"])}
        )

    data["Status_JSON"] = [gen_json(i) for i in range(n)]

    # 8. Delimited Values (Testing: convert_delimited_values)
    tags = ["electronics", "home", "sale", "new", "refurbished"]
    data["Tags"] = [",".join(random.sample(tags, random.randint(1, 3))) for _ in range(n)]

    # 9. Dictionary objects (Testing: convert_dict_to_json)
    data["Internal_Log"] = [{"event": "login", "id": i} if i % 10 == 0 else "N/A" for i in range(n)]

    # 10. Wide Format (Testing: melt_data)
    data["Year_2021"] = np.random.randint(100, 500, n)
    data["Year_2022"] = np.random.randint(200, 600, n)
    data["Year_2023"] = np.random.randint(300, 700, n)

    # 11. Low Cardinality (Testing: group_and_aggregate, pivot_data)
    data["Region"] = np.random.choice(["North", "South", "East", "West"], n)
    data["Category"] = np.random.choice(["Hardware", "Software", "Service"], n)

    # Create DataFrame
    df = pd.DataFrame(data)

    # 12. Add Duplicates (Testing: delete_duplicates)
    # We duplicate the first 10 rows and append them
    duplicates = df.head(10).copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # Save to CSV
    df.to_csv(filename, index=False)
    return df


if __name__ == "__main__":
    df_generated = generate_sample_data(n=1000, filename="sample_data.csv")
    print(f"Generated {len(df_generated)} records (including duplicates) in 'sample_data.csv'.")
    print("\nColumns available for rule testing:")
    print(df_generated.dtypes)
