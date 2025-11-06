import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt  # For plotting
import shap  # For SHAP explanations
import streamlit.components.v1 as components  # Add this import at the top if not present

# Load the saved model and preprocessing tools
try:
    with open('loan_best_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)

    if isinstance(artifacts, dict):
        model = artifacts.get('model')
        scaler = artifacts.get('scaler')
        le_target = artifacts.get('label_encoder')
        features = artifacts.get('features')
        print("✅ Model and scaler loaded from dictionary successfully!")
    elif isinstance(artifacts, (list, tuple)) and len(artifacts) >= 2:
        model = artifacts[0]
        scaler = artifacts[1]
        le_target = artifacts[2] if len(artifacts) > 2 else None
        features = artifacts[3] if len(artifacts) > 3 else None
        print("✅ Model and scaler loaded successfully!")
    elif hasattr(artifacts, 'predict') and hasattr(artifacts, 'transform'):
        model = artifacts
        scaler = artifacts
        le_target = None
        features = None
        print("✅ Model and scaler loaded successfully!")
    elif hasattr(artifacts, 'predict'):
        model = artifacts
        scaler = None
        le_target = None
        features = None
        print("✅ Model loaded successfully (scaler may be missing).")
    else:
        print("❌ Error: The pickle file does not contain a recognizable model or scaler.")
        model = None
        scaler = None
        le_target = None
        features = None

except FileNotFoundError:
    print("❌ Error: 'loan_best_model.pkl' not found. Please place the file in the same directory as this script.")
    model = None
    scaler = None
    le_target = None
    features = None
except Exception as e:
    print(f"❌ Error loading artifacts: {e}")
    model = None
    scaler = None
    le_target = None
    features = None

# Page configuration
st.set_page_config(page_title="Advanced Loan Eligibility", layout="centered")
st.title("🏦 Advanced Loan Eligibility Prediction")
st.subheader("Enter Applicant Details")

# User input widgets
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_emp = st.selectbox("Self Employed", ["Yes", "No"])
app_income = st.number_input("Applicant Income", min_value=1000, max_value=50000, value=5000)
coapp_income = st.number_input("Coapplicant Income", min_value=0, max_value=50000, value=2000)
loan_amt = st.number_input("Loan Amount (in thousands)", min_value=50, max_value=800, value=200)
term = st.selectbox("Loan Amount Term", [180, 240, 360, 480])
cred_hist = st.selectbox("Credit History", [1, 0])
prop_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

if st.button("Predict Loan Eligibility"):
    # Manual encodings
    cat_map = {
        "Gender": {"Male": 1, "Female": 0},
        "Married": {"Yes": 1, "No": 0},
        "Dependents": {"0": 0, "1": 1, "2": 2, "3+": 3},
        "Education": {"Graduate": 1, "Not Graduate": 0},
        "Self_Employed": {"Yes": 1, "No": 0},
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0}
    }

    input_dict = {
        "Gender": cat_map["Gender"][gender],
        "Married": cat_map["Married"][married],
        "Dependents": cat_map["Dependents"][dependents],
        "Education": cat_map["Education"][education],
        "Self_Employed": cat_map["Self_Employed"][self_emp],
        "ApplicantIncome": app_income,
        "CoapplicantIncome": coapp_income,
        "LoanAmount": loan_amt,
        "Loan_Amount_Term": term,
        "Credit_History": cred_hist,
        "Property_Area": cat_map["Property_Area"][prop_area]
    }

    try:
        vals = [input_dict[feat] for feat in features]
    except Exception as e:
        st.error(f"Feature mismatch: {e}")
        vals = None

    if vals is not None:
        if scaler is None:
            st.error("Error: The scaler could not be loaded.")
        else:
            try:
                X_input = np.array(vals).reshape(1, -1)
                X_input_scaled = scaler.transform(X_input)
                pred = model.predict(X_input_scaled)[0]
                probabilities = model.predict_proba(X_input_scaled)[0]  # [prob_rejected, prob_approved]

                if pred == 1:
                    st.success(f"✅ Loan Approved (Confidence {probabilities[1]:.2f})")
                else:
                    st.error(f"❌ Loan Rejected (Confidence {probabilities[0]:.2f})")

                # Add bar chart of input features
                try:
                    fig1, ax1 = plt.subplots(figsize=(10, 6))
                    ax1.bar(features, X_input[0])
                    ax1.set_title("Input Features and Their Values")
                    ax1.set_xlabel("Features")
                    ax1.set_ylabel("Encoded Values")
                    ax1.set_xticklabels(features, rotation=45, ha='right')
                    st.pyplot(fig1)
                except Exception as e:
                    st.error(f"Error generating input features plot: {e}")

                # Add SHAP explanation (robust numeric-only extraction; no shap.plots.force)
                try:
                    # create explainer and get raw output
                    explainer = shap.Explainer(model)
                    raw_shap = explainer(X_input_scaled)

                    # helper: extract numeric SHAP array for a single sample
                    def _extract_numeric_shap(obj, pred_idx=None):
                        # If it's an Explanation with .values
                        if hasattr(obj, "values"):
                            arr = obj.values
                        # If it's an array-like (numpy)
                        elif isinstance(obj, np.ndarray):
                            arr = obj
                        # If it's a sequence (Explanation array), try the first element
                        elif hasattr(obj, "__len__") and len(obj) > 0:
                            first = obj[0]
                            if hasattr(first, "values"):
                                arr = first.values
                            else:
                                arr = np.asarray(first)
                        else:
                            raise ValueError("Unsupported SHAP output type: " + repr(type(obj)))

                        # If multi-output (3D), select predicted class
                        if getattr(arr, "ndim", 0) == 3:
                            idx = int(pred) if pred is not None else (int(pred_idx) if pred_idx is not None else 0)
                            arr = arr[..., idx]
                        return np.ravel(np.asarray(arr))

                    sv = _extract_numeric_shap(raw_shap)

                    # feature names (fallback)
                    fnames = features if features is not None else [f"f{i}" for i in range(sv.shape[0])]

                    # plot horizontal bar chart from numeric SHAP values (reliable fallback)
                    import pandas as pd
                    shap_series = pd.Series(sv, index=fnames).sort_values()
                    fig_shap, ax_shap = plt.subplots(figsize=(8, max(3, len(shap_series) * 0.25)))
                    colors = ['#66b3ff' if v > 0 else '#ff9999' for v in shap_series]
                    shap_series.plot.barh(ax=ax_shap, color=colors)
                    ax_shap.set_title("SHAP feature contributions (positive increases approval)")
                    ax_shap.set_xlabel("SHAP value")
                    plt.tight_layout()
                    st.pyplot(fig_shap)

                except Exception as e:
                    st.warning("SHAP explanation unavailable; showing no explanation.")
                    # optional: log the detailed error to console for debugging
                    print("SHAP extraction error:", repr(e))

                # Add new pie chart for probabilities
                try:
                    labels = ['Rejected', 'Approved']
                    sizes = probabilities  # [prob_rejected, prob_approved]
                    fig3, ax3 = plt.subplots(figsize=(6, 6))
                    ax3.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#ff9999', '#66b3ff'])
                    ax3.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
                    ax3.set_title("Prediction Probability Distribution")
                    st.pyplot(fig3)
                except Exception as e:
                    st.error(f"Error generating pie chart: {e}")

            except Exception as e:
                st.error(f"Error during prediction: {e}")

st.caption("Advanced ML model using hyperparameter tuning and SHAP explainability.")