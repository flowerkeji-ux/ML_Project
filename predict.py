import pandas as pd
from sklearn.ensemble import RandomForestRegressor

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

y = train["hours_spent"]

X_train = train.drop(
    columns=["project_id", "hours_spent", "log_hours", "hours_bucket"],
    errors="ignore"
)

X_test = test.drop(
    columns=["project_id", "hours_spent", "log_hours", "hours_bucket"],
    errors="ignore"
)

X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

X_train, X_test = X_train.align(
    X_test, join="left", axis=1, fill_value=0
)

model = RandomForestRegressor(n_estimators=200, random_state=42)

model.fit(X_train, y)

predicted_hours = model.predict(X_test)

predictions = pd.DataFrame({
    "project_id": test["project_id"],
    "predicted_hours": predicted_hours
})

predictions.to_csv("predictions.csv", index=False)

print(predictions)