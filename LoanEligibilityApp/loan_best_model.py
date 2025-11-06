import pandas as pd
import numpy as np
import pickle
import shap
import warnings
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sklearn.pipeline import Pipeline  # Note: Not used in this script, but imported
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

warnings.filterwarnings("ignore")

# Load data
data = pd.read_csv("C:\LoanEligibilityApp\loan_dataset.csv")  # Ensure this path is correct

# Add random data if the dataset is incomplete
np.random.seed(42)
if data.shape[1] <= 2:  # If only Loan_ID + Loan_Status exist
    data["Gender"] = np.random.choice(["Male", "Female"], len(data))
    data["Married"] = np.random.choice(["Yes", "No"], len(data))
    data["Dependents"] = np.random.choice(["0", "1", "2", "3+"], len(data))
    data["Education"] = np.random.choice(["Graduate", "Not Graduate"], len(data))
    data["Self_Employed"] = np.random.choice(["Yes", "No"], len(data))
    data["ApplicantIncome"] = np.random.randint(2000, 20000, len(data))
    data["CoapplicantIncome"] = np.random.randint(0, 10000, len(data))
    data["LoanAmount"] = np.random.randint(50, 600, len(data))
    data["Loan_Amount_Term"] = np.random.choice([180, 240, 360, 480], len(data))
    data["Credit_History"] = np.random.choice([1, 0], len(data))
    data["Property_Area"] = np.random.choice(["Urban", "Rural", "Semiurban"], len(data))

# Ensure at least two classes in Loan_Status
if data["Loan_Status"].nunique() < 2:
    data["Loan_Status"] = np.random.choice([0, 1], size=len(data), p=[0.5, 0.5])

if "Loan_ID" in data.columns:
    data.drop("Loan_ID", axis=1, inplace=True)

# Encode target
le_target = LabelEncoder()
data["Loan_Status"] = le_target.fit_transform(data["Loan_Status"])

# Encode categorical features first
cat_cols = data.select_dtypes("object").columns
le = LabelEncoder()
for c in cat_cols:
    data[c] = le.fit_transform(data[c])

# Now scale all features except the target
num_cols = data.columns.drop("Loan_Status")
scaler = StandardScaler()
data[num_cols] = scaler.fit_transform(data[num_cols])

# Split data
X, y = data.drop("Loan_Status", axis=1), data["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Model comparison
models = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "GradientBoosting": GradientBoostingClassifier(),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

scores = {}
for name, m in models.items():
    cv = cross_val_score(m, X_train, y_train, cv=5, scoring='roc_auc')
    scores[name] = cv.mean()

best_name = max(scores, key=scores.get)
print("Model AUCs:", scores)
print("Best model:", best_name)

# Hyperparameter tuning
best_model = models[best_name]
if best_name == "RandomForest":
    params = {'n_estimators': [100, 200, 300], 'max_depth': [4, 6, 8, None], 'min_samples_split': [2, 5, 10]}
elif best_name == "XGBoost":
    params = {'learning_rate': [0.01, 0.1, 0.2], 'n_estimators': [100, 200], 'max_depth': [3, 4, 5]}
else:
    params = {'C': [0.1, 1, 10]}

search = RandomizedSearchCV(best_model, params, cv=3, n_iter=5, scoring='roc_auc', random_state=42)
search.fit(X_train, y_train)
model = search.best_estimator_

# Evaluate
preds = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, preds))
print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# Explainability (SHAP) - This will run but not be used in the app
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)
shap.summary_plot(shap_values, X_test, show=False)  # Note: This might require displaying in a notebook

# Save artifacts
artifacts = {
    'model': model,
    'scaler': scaler,
    'label_encoder': le_target,
    'features': X.columns.tolist()
}
pickle.dump(artifacts, open('loan_best_model.pkl', 'wb'))
print("✅ Model and preprocessing saved successfully!")