
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Early Warning System",
    page_icon="🎓",
    layout="wide"
)

# Root project directory
BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():

    preprocessor = joblib.load(
        BASE_DIR / "preprocessor.pkl"
    )

    encoder = joblib.load(
        BASE_DIR / "label_encoder.pkl"
    )

    classifier = xgb.XGBClassifier()

    classifier.load_model(
        str(BASE_DIR / "xgb_model.json")
    )

    return preprocessor, encoder, classifier


@st.cache_data
def load_data():

    return pd.read_csv(
        BASE_DIR / "student_data.csv"
    )


try:

    preprocessor, encoder, classifier = load_model()
    df = load_data()

    if "Target" not in df.columns:
        raise ValueError("Target column is missing from student_data.csv")

    FEATURES = df.drop(columns=["Target"])

    DROPOUT_INDEX = list(encoder.classes_).index("Dropout")

except Exception as e:

    st.error("Unable to load project files.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def transform_data(data):

    transformed = preprocessor.transform(data)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return transformed


def predict_students(data):

    transformed = transform_data(data)

    predictions = classifier.predict(
        transformed
    ).astype(int)

    probabilities = classifier.predict_proba(
        transformed
    )

    outcomes = encoder.inverse_transform(
        predictions
    )

    dropout_probabilities = probabilities[:, DROPOUT_INDEX]

    risk_levels = []

    for probability in dropout_probabilities:

        if probability >= 0.70:
            risk_levels.append("High Risk")

        elif probability >= 0.40:
            risk_levels.append("Medium Risk")

        else:
            risk_levels.append("Low Risk")

    return (
        transformed,
        outcomes,
        dropout_probabilities,
        risk_levels
    )


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("🎓 Student Early Warning")

st.sidebar.caption(
    "Explainable AI-Based Academic Risk Prediction"
)

st.sidebar.info(
    "A research prototype for early identification "
    "of students who may be at risk of academic dropout."
)

st.sidebar.write("**Algorithm:** XGBoost")
st.sidebar.write("**Explainability:** SHAP")
st.sidebar.write("**Dataset:** UCI Student Dataset")


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.title("🎓 Student Early Warning System")

st.subheader(
    "An Explainable AI-Based Academic Risk Prediction "
    "and Intervention System"
)

st.success(
    "Machine Learning Model Loaded Successfully!"
)

st.divider()


# ==========================================
# 6. NAVIGATION TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dashboard Overview",
    "👨‍🎓 Individual Prediction",
    "🚨 Bulk Risk Analysis",
    "📈 Model Performance",
    "📁 New Student Upload"
])


# ==========================================
# TAB 1: DASHBOARD OVERVIEW
# ==========================================

with tab1:

    st.header("Dashboard Overview")

    total_students = len(df)

    outcome_counts = df["Target"].value_counts()

    dropout_count = outcome_counts.get("Dropout", 0)
    enrolled_count = outcome_counts.get("Enrolled", 0)
    graduate_count = outcome_counts.get("Graduate", 0)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", total_students)
    col2.metric("Dropout Students", dropout_count)
    col3.metric("Enrolled Students", enrolled_count)
    col4.metric("Graduate Students", graduate_count)

    st.divider()

    st.subheader("Student Academic Outcome Distribution")

    chart_data = pd.DataFrame({
        "Academic Outcome": [
            "Dropout",
            "Enrolled",
            "Graduate"
        ],
        "Number of Students": [
            dropout_count,
            enrolled_count,
            graduate_count
        ]
    })

    st.bar_chart(
        chart_data,
        x="Academic Outcome",
        y="Number of Students"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Academic Outcome Summary")

        st.dataframe(
            chart_data,
            hide_index=True,
            width="stretch"
        )

    with col2:

        st.subheader("Project Information")

        st.write("**Machine Learning:** XGBoost")
        st.write("**Dataset Records:** 4,424")
        st.write("**Input Features:** 30")
        st.write("**Prediction Classes:** 3")
        st.write("**Explainable AI:** SHAP")

    st.info(
        "These statistics show actual dataset outcomes, "
        "not model-generated predictions."
    )


# ==========================================
# TAB 2: INDIVIDUAL STUDENT PREDICTION
# ==========================================

with tab2:

    st.header("Individual Student Risk Prediction")

    student_index = st.selectbox(
        "Select Student",
        range(len(df)),
        format_func=lambda x: f"Student {x + 1}"
    )

    student = FEATURES.iloc[[student_index]]

    st.subheader("Selected Student Information")

    st.dataframe(
        student,
        width="stretch"
    )

    if st.button(
        "Predict Academic Risk",
        type="primary",
        key="individual_predict"
    ):

        try:

            transformed, outcomes, dropout_probs, risks = (
                predict_students(student)
            )

            prediction = outcomes[0]
            dropout_probability = dropout_probs[0]
            risk_level = risks[0]

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Academic Outcome",
                prediction
            )

            col2.metric(
                "Dropout Probability",
                f"{dropout_probability * 100:.2f}%"
            )

            st.subheader("Academic Risk Classification")

            if risk_level == "High Risk":

                st.error("🚨 HIGH RISK")

            elif risk_level == "Medium Risk":

                st.warning("⚠️ MEDIUM RISK")

            else:

                st.success("✅ LOW RISK")

            st.divider()

            st.subheader("Intervention Recommendations")

            if risk_level == "High Risk":

                st.write("- Arrange individual academic counseling.")
                st.write("- Provide additional academic support.")
                st.write("- Monitor attendance and academic progress.")
                st.write("- Arrange regular mentor meetings.")

            elif risk_level == "Medium Risk":

                st.write("- Monitor academic performance regularly.")
                st.write("- Encourage consistent study habits.")
                st.write("- Provide mentoring support.")
                st.write("- Review academic progress periodically.")

            else:

                st.write("- Continue regular academic monitoring.")
                st.write("- Encourage consistent study habits.")
                st.write("- Provide career guidance.")

            # SHAP EXPLANATION

            st.divider()

            st.header("🔍 Explainable AI - SHAP Analysis")

            st.write(
                "SHAP identifies which features contribute "
                "to the model's Dropout score."
            )

            explainer = shap.TreeExplainer(classifier)

            shap_explanation = explainer(transformed)

            shap_values = shap_explanation.values
            base_values = shap_explanation.base_values

            feature_names = preprocessor.get_feature_names_out()

            if shap_values.ndim == 3:

                student_shap_values = shap_values[
                    0, :, DROPOUT_INDEX
                ]

                student_base_value = base_values[
                    0, DROPOUT_INDEX
                ]

            else:

                student_shap_values = shap_values[0]
                student_base_value = base_values[0]

            explanation = shap.Explanation(
                values=student_shap_values,
                base_values=student_base_value,
                data=transformed[0],
                feature_names=feature_names
            )

            st.subheader("1. Individual Student Explanation")

            st.caption(
                "Positive SHAP values increase the model's "
                "Dropout score; negative values decrease it."
            )

            shap.plots.waterfall(
                explanation,
                max_display=12,
                show=False
            )

            st.pyplot(plt.gcf())
            plt.close("all")

            st.subheader("2. Top Important Features")

            importance = np.abs(student_shap_values)

            top_indices = np.argsort(importance)[-10:]

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.barh(
                feature_names[top_indices],
                importance[top_indices]
            )

            ax.set_xlabel("Absolute SHAP Value")
            ax.set_title(
                "Top 10 Features Influencing Dropout Score"
            )

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.info(
                "SHAP values explain the model's raw output score, "
                "not the dropout probability directly."
            )

        except Exception as e:

            st.error("Prediction or SHAP analysis failed.")
            st.exception(e)


# ==========================================
# TAB 3: BULK STUDENT RISK ANALYSIS
# ==========================================

with tab3:

    st.header("Bulk Student Risk Analysis")

    st.write(
        "Analyze the academic risk of all students "
        "available in the dataset."
    )

    if st.button(
        "Analyze All Students",
        type="primary",
        key="bulk_analyze"
    ):

        with st.spinner("Analyzing student records..."):

            try:

                _, outcomes, probabilities, risks = predict_students(
                    FEATURES
                )

                bulk_results = FEATURES.copy()

                bulk_results.insert(
                    0,
                    "Student ID",
                    [f"Student {i + 1}" for i in range(len(df))]
                )

                bulk_results["Predicted Outcome"] = outcomes

                bulk_results["Dropout Probability (%)"] = (
                    probabilities * 100
                ).round(2)

                bulk_results["Risk Level"] = risks

                st.session_state["bulk_results"] = bulk_results

            except Exception as e:

                st.error("Bulk analysis failed.")
                st.exception(e)

    if "bulk_results" in st.session_state:

        results = st.session_state["bulk_results"]

        st.divider()

        st.subheader("Risk Summary")

        risk_counts = results["Risk Level"].value_counts()

        high_count = risk_counts.get("High Risk", 0)
        medium_count = risk_counts.get("Medium Risk", 0)
        low_count = risk_counts.get("Low Risk", 0)

        col1, col2, col3 = st.columns(3)

        col1.metric("High Risk Students", high_count)
        col2.metric("Medium Risk Students", medium_count)
        col3.metric("Low Risk Students", low_count)

        st.divider()

        st.subheader("Student Risk Distribution")

        risk_chart = pd.DataFrame({
            "Risk Level": [
                "High Risk",
                "Medium Risk",
                "Low Risk"
            ],
            "Students": [
                high_count,
                medium_count,
                low_count
            ]
        })

        st.bar_chart(
            risk_chart,
            x="Risk Level",
            y="Students"
        )

        st.divider()

        st.subheader("Filter Students by Risk")

        selected_risk = st.selectbox(
            "Select Risk Category",
            ["All", "High Risk", "Medium Risk", "Low Risk"]
        )

        if selected_risk == "All":

            filtered_results = results

        else:

            filtered_results = results[
                results["Risk Level"] == selected_risk
            ]

        st.write(
            f"Showing {len(filtered_results)} student records"
        )

        st.dataframe(
            filtered_results,
            width="stretch",
            hide_index=True
        )

        csv_data = filtered_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Risk Analysis CSV",
            data=csv_data,
            file_name="student_risk_analysis.csv",
            mime="text/csv"
        )

        st.warning(
            "These are model-generated screening results "
            "on the available dataset records. They are not "
            "independent test-set performance results."
        )


# ==========================================
# TAB 4: MODEL PERFORMANCE
# ==========================================

with tab4:

    st.header("Machine Learning Model Performance")

    st.write(
        "Performance results from the previously evaluated "
        "80/20 stratified test split."
    )

    st.metric(
        "XGBoost Accuracy",
        "73.56%"
    )

    st.divider()

    performance_data = pd.DataFrame({

        "Class": [
            "Dropout",
            "Enrolled",
            "Graduate"
        ],

        "Precision": [
            0.78,
            0.47,
            0.77
        ],

        "Recall": [
            0.72,
            0.30,
            0.90
        ],

        "F1-Score": [
            0.75,
            0.37,
            0.83
        ]

    })

    st.subheader("Classification Report")

    st.dataframe(
        performance_data,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Confusion Matrix")

    cm = np.array([
        [204, 28, 52],
        [42, 48, 69],
        [16, 27, 399]
    ])

    fig, ax = plt.subplots(figsize=(8, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=encoder.classes_
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    ax.set_title("XGBoost Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Performance Interpretation")

    st.write(
        "- Dropout Recall: 72% — the model identifies "
        "many students who actually dropped out."
    )

    st.write(
        "- Enrolled Recall: 30% — the model struggles "
        "to identify continuing students."
    )

    st.write(
        "- Graduate Recall: 90% — the model performs "
        "strongly for the Graduate class."
    )

    st.warning(
        "The model has limitations, particularly for the "
        "Enrolled class. Further validation and improvement "
        "are necessary before real-world deployment."
    )


# ==========================================
# TAB 5: NEW STUDENT CSV UPLOAD
# ==========================================

with tab5:

    st.header("New Student Data Upload")

    st.write(
        "Upload a CSV file containing student information "
        "with the same 30 input features used during training."
    )

    st.info(
        "Do not include the Target column. The CSV must use "
        "the exact original feature names and compatible values."
    )

    uploaded_file = st.file_uploader(
        "Upload Student CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            new_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Student Data")

            st.dataframe(
                new_data.head(),
                width="stretch"
            )

            missing_columns = [
                col for col in FEATURES.columns
                if col not in new_data.columns
            ]

            extra_columns = [
                col for col in new_data.columns
                if col not in FEATURES.columns
            ]

            if missing_columns or extra_columns:

                st.error(
                    "CSV columns do not match the training features."
                )

                if missing_columns:
                    st.write("Missing columns:", missing_columns)

                if extra_columns:
                    st.write("Unexpected columns:", extra_columns)

            else:

                new_data = new_data[FEATURES.columns]

                if st.button(
                    "Predict Uploaded Students",
                    type="primary",
                    key="upload_predict"
                ):

                    _, outcomes, probabilities, risks = (
                        predict_students(new_data)
                    )

                    upload_results = pd.DataFrame({

                        "Predicted Outcome": outcomes,

                        "Dropout Probability (%)": (
                            probabilities * 100
                        ).round(2),

                        "Risk Level": risks

                    })

                    st.subheader("New Student Prediction Results")

                    st.dataframe(
                        upload_results,
                        width="stretch",
                        hide_index=True
                    )

                    st.download_button(
                        "Download Prediction Report",
                        data=upload_results.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="new_student_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error("Unable to process uploaded CSV.")
            st.exception(e)


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Early Warning System | "
    "XGBoost + SHAP | Academic Research Prototype"
)

st.caption(
    "Risk thresholds are provisional and require validation. "
    "Predictions should support, not replace, academic judgment."
)
