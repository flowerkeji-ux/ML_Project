import pandas as pd

df = pd.read_csv("train_data.csv")

df["hours_per_active_day"] = (
    df["hours_spent"] / df["active_commit_days"].replace(0, pd.NA)
)

df["lines_per_hour"] = (
    df["lines_added_total"] / df["hours_spent"].replace(0, pd.NA)
)

limit = df["lines_per_hour"].quantile(0.90)

df["warning"] = (
    (df["hours_per_active_day"] > 24 * df["num_commit_authors"]) |
    (df["lines_per_hour"] > limit) |
    ((df["active_commit_days"] == 0) & (df["hours_spent"] > 0))


)


results = df[df["warning"]].sort_values(
    "lines_per_hour", ascending=False
)


print(results[[
    "project_id",
    "hours_spent",
    "active_commit_days",
    "num_commits",
    "lines_added_total",
    "lines_per_hour",
    "warning"
]])

results.to_csv("predictions.csv", index=False)

