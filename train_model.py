import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

print("Loading historical data...")
df = pd.read_csv('historical_quotes.csv')

# Manual categorical encoding
categorical_cols = ['Project_Type', 'Client_Size', 'Project_Urgency', 'Client_Relationship', 'Client_Region']
df_encoded = pd.get_dummies(df, columns=categorical_cols)

# Ensure bool is converted to int (True/False to 1/0)
df_encoded['Post_Launch_Support'] = df_encoded['Post_Launch_Support'].astype(int)

features = [col for col in df_encoded.columns if col != 'Actual_Quoted_Price']

X = df_encoded[features]
y = df_encoded['Actual_Quoted_Price']

# Manual train/test split (80/20)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print("Training XGBoost Regressor...")
model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=200, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

# Evaluation metrics manually
y_pred = model.predict(X_test)
mae = np.mean(np.abs(y_test - y_pred))
ss_res = np.sum((y_test - y_pred)**2)
ss_tot = np.sum((y_test - np.mean(y_test))**2)
r2 = 1 - (ss_res / ss_tot)

print(f"Training Complete!")
print(f"Mean Absolute Error: ${mae:,.2f}")
print(f"R-Squared Score: {r2:.4f}")

# Save the model and the exact feature columns used (critical for prediction)
model_data = {
    'model': model,
    'features': features
}
model_file = 'quote_predictor_model.pkl'
joblib.dump(model_data, model_file)
print(f"Model saved as {model_file}")
