import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

# Load dataset
df = pd.read_csv("D:/PROJECTS/CODES/ML/Medical-Cost-Estimator/data/insurance.csv")
print(df.head())

# Encode categorical features
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
df_encoded = df_encoded.astype(int)
print(df_encoded.head())

# Features and target
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Support Vector Regression": SVR(kernel='rbf'),
}

# Evaluate each model
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R² Score": round(r2, 4)
    })

# Display results
results_df = pd.DataFrame(results)
print("\n Regression Model Comparison:")
print(results_df.sort_values(by="R² Score", ascending=False))

# Plot R² scores
plt.figure(figsize=(10,6))
plt.bar(results_df['Model'], results_df['R² Score'], color='skyblue')
plt.title("Model Comparison: R² Scores")
plt.ylabel("R² Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(True)
plt.savefig("D:/PROJECTS/CODES/ML/Medical-Cost-Estimator/visuals/model_comparision_r2.png")
plt.show()
