import pandas as pd

df = pd.read_csv("train_data.csv")

print(df.describe())

print(df.columns)
df["warning_score"] = 0

df["large_first_commit"] = df["pct_code_in_first_commit"] >= 0.7


df["generic_messages"] = df["pct_generic_commit_msgs"] >= 0.8


df["huge_commit"] = (
    df["max_lines_in_one_commit"] >
    df["median_lines_per_commit"] * 10
) & (df["max_lines_in_one_commit"] > 1000)
    


#
print(df["huge_commit"].value_counts())

df["few_commits"] = (
    (df["num_commits"] <= 3) &
    (df["pct_code_in_first_commit"] >= 0.80)
)

warning_columns = [
    "large_first_commit",
    "generic_messages",
    "huge_commit",
    "few_commits"
 ]
df["warning_score"] = df[warning_columns].sum(axis=1)

suspicious_projects = df[df["warning_score"] >= 2]
print(suspicious_projects)

suspicious_projects.to_csv("suspicious_projects.csv", index=False)