import pandas as pd

price_data = pd.read_excel(
    "data/Medibuddy Insurance Data Price (1) (2).xlsx"
)

personal_data = pd.read_excel(
    "data/Medibuddy insurance data personal details (1) (2).xlsx"
)

print("\nINSURANCE PRICE DATA")
print(price_data.head())

print("\nPERSONAL DETAILS DATA")
print(personal_data.head())

print("\nPrice Dataset Shape:", price_data.shape)
print("Personal Dataset Shape:", personal_data.shape)


print("\nPrice Dataset Columns:")
print(price_data.columns.tolist())

print("\nPersonal Dataset Columns:")
print(personal_data.columns.tolist())

print("\nChecking Policy Numbers")

print("Price dataset:")
print(price_data["Policy no."].head())

print("\nPersonal dataset:")
print(personal_data["Policy no."].head())

merged_data = pd.merge(
    personal_data,
    price_data,
    on="Policy no.",
    how="inner"
)

print("\nMERGED MEDIBUDDY DATA")
print(merged_data.head())
print("\nMerged Dataset Shape:", merged_data.shape)

print("\nMerged Dataset Columns:")
print(merged_data.columns.tolist())

merged_data.to_csv(
    "outputs/medibuddy_merged_data.csv",
    index=False
)

print("\nMerged dataset saved successfully!")



print("\n========== DATA QUALITY CHECK ==========")

print("\nDataset Information:")
merged_data.info()

print("\nMissing Values:")
print(merged_data.isnull().sum())

print("\nDuplicate Records:")
print(merged_data.duplicated().sum())

print("\nStatistical Summary:")
print(merged_data.describe())

print("\nData quality check completed!")

print("\n========== MISSING VALUES ==========")
print(merged_data.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(merged_data.duplicated().sum())

cleaned_data = merged_data.copy()

cleaned_data.to_csv(
    "outputs/medibuddy_cleaned_data.csv",
    index=False
)

print("\nClean dataset saved successfully!")

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("outputs/medibuddy_cleaned_data.csv")

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="age",
    y="charges in INR"
)

plt.title("Age vs Insurance Charges")
plt.xlabel("Age")
plt.ylabel("Insurance Charges (INR)")

plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="sex",
    y="charges in INR"
)

plt.title("Gender vs Insurance Charges")
plt.xlabel("Gender")
plt.ylabel("Insurance Charges (INR)")
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="smoker",
    y="charges in INR"
)
plt.title("Smoker vs Insurance Charges")
plt.xlabel("Smoker")
plt.ylabel("Insurance Charges (INR)")
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="bmi",
    y="charges in INR"
)
plt.title("BMI vs Insurance Charges")
plt.xlabel("BMI")
plt.ylabel("Insurance Charges (INR)")
plt.tight_layout()
plt.show()
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="region",
    y="charges in INR"
)
plt.title("Region vs Insurance Charges")
plt.xlabel("Region")
plt.ylabel("Insurance Charges (INR)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="children",
    y="charges in INR"
)
plt.title("Children vs Insurance Charges")
plt.xlabel("Number of Children")
plt.ylabel("Insurance Charges (INR)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True
)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Policyholders")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ml_data = df.copy()

ml_data = ml_data.drop(columns=["Policy no."], errors="ignore")

categorical_columns = ["sex", "smoker", "region"]

label_encoders = {}

for column in categorical_columns:
    encoder = LabelEncoder()
    ml_data[column] = encoder.fit_transform(ml_data[column])
    label_encoders[column] = encoder

X = ml_data.drop(columns=["charges in INR"])
y = ml_data["charges in INR"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nFEATURE PREPARATION COMPLETED")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Target variable: Insurance Charges")
print("Input features:", X.columns.tolist())

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

mae = mean_absolute_error(y_test, linear_predictions)
mse = mean_squared_error(y_test, linear_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, linear_predictions)

print("\nLINEAR REGRESSION RESULTS")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

rf_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2
)
rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_mse = mean_squared_error(y_test, rf_predictions)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_predictions)

print("\nRANDOM FOREST REGRESSION RESULTS")
print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "MSE": [mse, rf_mse],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print("\nMACHINE LEARNING MODEL COMPARISON")
print(comparison)

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

rf = RandomForestRegressor(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

tuned_predictions = best_model.predict(X_test)


tuned_mae = mean_absolute_error(y_test, tuned_predictions)
tuned_mse = mean_squared_error(y_test, tuned_predictions)
tuned_rmse = np.sqrt(tuned_mse)
tuned_r2 = r2_score(y_test, tuned_predictions)

print("\nHYPERPARAMETER TUNING RESULTS")
print("Best Parameters:", grid_search.best_params_)
print("Best CV R2 Score:", grid_search.best_score_)

print("\nTUNED MODEL PERFORMANCE")
print("MAE:", tuned_mae)
print("MSE:", tuned_mse)
print("RMSE:", tuned_rmse)
print("R2 Score:", tuned_r2)

import joblib

model_package = {
    "model": best_model,
    "label_encoders": label_encoders,
    "feature_columns": X.columns.tolist()
}

joblib.dump(
    model_package,
    "outputs/best_insurance_model.pkl"
)

print("\nBEST MODEL SAVED SUCCESSFULLY!")
print("File: outputs/best_insurance_model.pkl")

new_customer = pd.DataFrame([{
    "age": 30,
    "sex": "female",
    "bmi": 25.5,
    "children": 1,
    "smoker": "no",
    "region": "southeast"
}])

for column in ["sex", "smoker", "region"]:
    new_customer[column] = (
        label_encoders[column].transform(new_customer[column])
    )

new_customer = new_customer[X.columns]

predicted_charges = best_model.predict(new_customer)

print("\nNEW CUSTOMER INSURANCE PREDICTION")
print("Customer Details:")
print(new_customer)
print("Predicted Insurance Charges: INR", round(predicted_charges[0], 2))

validation_data = pd.DataFrame({
    "Actual Charges": y_test.values,
    "Predicted Charges": tuned_predictions
})

validation_data["Difference"] = (
    validation_data["Actual Charges"]
    - validation_data["Predicted Charges"]
)

print("\nMODEL VALIDATION RESULTS")
print(validation_data.head(10))

validation_data.to_csv(
    "outputs/model_validation_results.csv",
    index=False
)

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x=y_test,
    y=tuned_predictions
)
plt.xlabel("Actual Insurance Charges")
plt.ylabel("Predicted Insurance Charges")
plt.title("Actual vs Predicted Insurance Charges")

plt.tight_layout()
plt.show()

residuals = y_test.values - tuned_predictions

plt.figure(figsize=(8, 5))
sns.histplot(residuals, bins=30, kde=True)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")

plt.tight_layout()
plt.show()

print("\nMODEL VALIDATION COMPLETED!")
print("Validation results saved successfully!")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

os.makedirs("outputs", exist_ok=True)

validation_data = pd.DataFrame({
    "Actual Charges": y_test.values,
    "Predicted Charges": tuned_predictions
})

validation_data["Difference"] = (
    validation_data["Actual Charges"]
    - validation_data["Predicted Charges"]
)

validation_data.to_csv(
    "outputs/model_validation_results.csv",
    index=False
)


importance_data = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance_data = importance_data.sort_values(
    by="Importance",
    ascending=False
)

importance_data.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=importance_data,
    x="Importance",
    y="Feature"
)
plt.title("Insurance Charges - Feature Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x=y_test,
    y=tuned_predictions
)
plt.xlabel("Actual Insurance Charges")
plt.ylabel("Predicted Insurance Charges")
plt.title("Actual vs Predicted Charges")
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png")
plt.close()

residuals = y_test.values - tuned_predictions

plt.figure(figsize=(8, 5))
sns.histplot(residuals, bins=30, kde=True)
plt.title("Prediction Error Distribution")
plt.xlabel("Prediction Error")
plt.tight_layout()
plt.savefig("outputs/prediction_errors.png")
plt.close()

final_comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Tuned Random Forest"
    ],
    "MAE": [mae, rf_mae, tuned_mae],
    "RMSE": [rmse, rf_rmse, tuned_rmse],
    "R2 Score": [r2, rf_r2, tuned_r2]
})

final_comparison.to_csv(
    "outputs/final_model_comparison.csv",
    index=False
)


final_package = {
    "model": best_model,
    "label_encoders": label_encoders,
    "feature_columns": X.columns.tolist()
}

joblib.dump(
    final_package,
    "outputs/final_medibuddy_model.pkl"
)


new_customer = pd.DataFrame([{
    "age": 30,
    "sex": "female",
    "bmi": 25.5,
    "children": 1,
    "smoker": "no",
    "region": "southeast"
}])

for column in ["sex", "smoker", "region"]:
    new_customer[column] = (
        label_encoders[column].transform(new_customer[column])
    )

new_customer = new_customer[X.columns]

prediction = best_model.predict(new_customer)

prediction_result = pd.DataFrame({
    "Predicted Insurance Charges (INR)": [round(prediction[0], 2)]
})

prediction_result.to_csv(
    "outputs/sample_customer_prediction.csv",
    index=False
)


with open("outputs/project_summary.txt", "w") as file:
    file.write("MEDIBUDDY INSURANCE CAPSTONE PROJECT\n")
    file.write("------------------------------------\n")
    file.write("Dataset records: " + str(len(df)) + "\n")
    file.write("Training records: " + str(len(X_train)) + "\n")
    file.write("Testing records: " + str(len(X_test)) + "\n")
    file.write("Best Model: Tuned Random Forest Regression\n")
    file.write("MAE: " + str(tuned_mae) + "\n")
    file.write("RMSE: " + str(tuned_rmse) + "\n")
    file.write("R2 Score: " + str(tuned_r2) + "\n")
    file.write(
        "Sample Customer Prediction: INR "
        + str(round(prediction[0], 2))
    )


print("\n====================================")
print("MEDIBUDDY PROJECT COMPLETED")
print("====================================")

print("\nFINAL MODEL COMPARISON")
print(final_comparison)

print("\nFEATURE IMPORTANCE")
print(importance_data)

print("\nSAMPLE CUSTOMER PREDICTION")
print("Predicted Charges: INR", round(prediction[0], 2))

print("\nALL FINAL FILES SAVED IN OUTPUTS FOLDER!")



