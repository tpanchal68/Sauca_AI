import pandas as pd

# 1. Load your dataset
df = pd.read_csv("Lottery_Powerball_Numbers_since_2010.csv")

# 2. Split the 'full_name' column (example) by whitespace
# n=1 limits the split to the first whitespace if you only want two columns
# expand=True is what creates the new columns
split_data = df["Winning Numbers"].str.split(r"\s+", expand=True)

# 3. Rename the new columns as needed
# (Adjust the number of names based on how many splits occur)
split_data.columns = ["num_1", "num_2", "num_3", "num_4", "num_5", "num_6"]

# 4. Join the new columns back to the original dataframe
# and optionally drop the original unsplit column
df = pd.concat([df, split_data], axis=1).drop("Winning Numbers", axis=1)
cols = [c for c in df.columns if c != "Multiplier"] + ["Multiplier"]
df = df[cols]
df["Multiplier"] = df["Multiplier"].astype("Int64")
df["Draw Date"] = pd.to_datetime(df["Draw Date"])
df = df.sort_values(by="Draw Date", ascending=True).reset_index(drop=True)
print(df.head())
print(df.shape)
df.to_csv("Ordered_Powerball_Numbers.csv")
