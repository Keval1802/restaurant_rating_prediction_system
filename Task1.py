import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# Load dataset
df = pd.read_csv('Dataset.csv')

# Preprocessing
df['Votes'] = df['Votes'].fillna(0).astype(int)
df['Average Cost for two'] = df['Average Cost for two'].fillna(df['Average Cost for two'].median())

# Yes/No encoding
bool_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now']
for col in bool_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# Currency conversion
currency_to_usd = {
    'Botswana Pula(P)': 0.075,
    'Brazilian Real(R$)': 0.19,
    'Dollar($)': 1.0,
    'Emirati Diram(AED)': 0.27,
    'Indian Rupees(Rs.)': 0.012,
    'Indonesian Rupiah(IDR)': 0.000062,
    'NewZealand($)': 0.61,
    'Pounds(£)': 1.28,
    'Qatari Rial(QR)': 0.27,
    'Rand(R)': 0.055,
    'Sri Lankan Rupee(LKR)': 0.0033,
    'Turkish Lira(TL)': 0.031
}

df['Cost_USD'] = df.apply(
    lambda row: row['Average Cost for two'] * currency_to_usd.get(row['Currency'], np.nan),
    axis=1
)

df.dropna(subset=['Cost_USD'], inplace=True)
df.drop(columns=['Average Cost for two', 'Currency', 'City'], inplace=True)  # <--- Drop 'City'

# Label encoding
le = LabelEncoder()
df['Restaurant Name'] = le.fit_transform(df['Restaurant Name'].astype(str))

# Feature selection
feature_cols = ['Restaurant Name', 'Votes', 'Cost_USD','Has Table booking', 'Has Online delivery', 'Is delivering now','Price range']

X = df[feature_cols]
y = df['Aggregate rating']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost model with hyperparameter tuning
xgb = XGBRegressor(random_state=42)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1],
    'reg_lambda': [1, 1.5]
}

grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='r2',
    cv=5,
    verbose=1,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# Save model
joblib.dump(best_model, 'restaurant_rating_model_xgb.pkl')

# Evaluation
y_pred = best_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='r2')

print("Best Parameters:", grid_search.best_params_)
print("MSE:", mse)
print("R²:", r2)
print("Cross-Validation R² Scores:", cv_scores)
print("Mean Cross-Validated R²:", np.mean(cv_scores))

# After fitting the model (best_model)
importances = best_model.feature_importances_
features = X.columns

plt.figure(figsize=(8, 5))
plt.barh(features, importances)
plt.xlabel("Feature Importance")
plt.title("XGBoost Feature Importance")
plt.show()
