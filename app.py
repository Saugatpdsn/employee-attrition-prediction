
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models" / "employee_attrition_model.pkl"
    )
    threshold = joblib.load(
        BASE_DIR / "models" / "classification_threshold.pkl"
    )
    return model, threshold

model, threshold = load_model()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.main-title {
    font-size: 34px;
    font-weight: 750;
    letter-spacing: -1px;
}

.subtitle {
    color: #9CA3AF;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-heading {
    font-size: 21px;
    font-weight: 650;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07);
    border: 1px solid rgba(128,128,128,0.18);
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 9px;
    min-height: 45px;
    font-weight: 650;
}

.result-card {
    padding: 22px;
    border-radius: 13px;
    border: 1px solid rgba(128,128,128,0.25);
    margin-top: 15px;
    margin-bottom: 15px;
}

.small-text {
    color: #9CA3AF;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📊 Attrition AI")

    st.caption("Employee Analytics Platform")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select section",
        ["Prediction Dashboard", "About Project"],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Features:** 21")
    st.write("**Classification threshold:** 30%")
    st.write("**Dataset size:** 1,470 records")

    st.divider()

    st.caption("Employee Attrition Prediction")
    st.caption("Machine Learning Project")

# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

if page == "About Project":

    st.title("About the Project")

    st.write(
        "An educational machine learning project that explores "
        "employee attrition patterns using HR analytics data."
    )

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    col1.info("Python\n\nMachine Learning")
    col2.info("MySQL\n\nData Management")
    col3.info("Streamlit\n\nDashboard")

    st.subheader("Model Details")

    st.write("""
    - Algorithm: Logistic Regression
    - Hyperparameter tuning: GridSearchCV
    - Validation: Stratified 5-Fold Cross-Validation
    - Feature preprocessing: StandardScaler and OneHotEncoder
    - Classification threshold: 0.30
    """)

    st.subheader("Model Evaluation")

    st.caption(
        "Previous test-set evaluation using threshold 0.30"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "82.99%")
    c2.metric("Precision", "46.94%")
    c3.metric("Recall", "48.94%")
    c4.metric("F1 Score", "47.92%")

    st.warning(
        "Educational demonstration only. This model is not "
        "validated for real employment decisions."
    )

# ==========================================
# PREDICTION DASHBOARD
# ==========================================

else:

    st.markdown(
        '<div class="main-title">Employee Attrition Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore employee information and demonstrate '
        'machine learning predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    # Top metrics
    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Records", "1,470")
    c2.metric("Model Features", "21")
    c3.metric("Prediction Threshold", "30%")

    st.divider()

    st.subheader("Employee Information")

    st.caption(
        "Complete the following sections to generate a model prediction."
    )

    # ======================================
    # INPUT FORM
    # ======================================

    with st.form("employee_form"):

        # PERSONAL INFORMATION

        st.markdown(
            '<div class="section-heading">👤 Personal Information</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age", 18, 60, 30
            )

        with col2:
            education = st.selectbox(
                "Education Level", [1, 2, 3, 4, 5]
            )

        with col3:
            distance = st.number_input(
                "Distance From Home",
                min_value=1,
                max_value=29,
                value=5
            )

        col1, col2 = st.columns(2)

        with col1:
            education_field = st.selectbox(
                "Education Field",
                [
                    "Life Sciences",
                    "Medical",
                    "Marketing",
                    "Technical Degree",
                    "Human Resources",
                    "Other"
                ]
            )

        with col2:
            department = st.selectbox(
                "Department",
                [
                    "Sales",
                    "Research & Development",
                    "Human Resources"
                ]
            )

        st.divider()

        # JOB INFORMATION

        st.markdown(
            '<div class="section-heading">💼 Job Information</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            job_role = st.selectbox(
                "Job Role",
                [
                    "Sales Executive",
                    "Research Scientist",
                    "Laboratory Technician",
                    "Manufacturing Director",
                    "Healthcare Representative",
                    "Manager",
                    "Sales Representative",
                    "Research Director",
                    "Human Resources"
                ]
            )

        with col2:
            business_travel = st.selectbox(
                "Business Travel",
                [
                    "Travel_Rarely",
                    "Travel_Frequently",
                    "Non-Travel"
                ]
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            job_level = st.selectbox(
                "Job Level", [1, 2, 3, 4, 5]
            )

        with col2:
            monthly_income = st.number_input(
                "Monthly Income",
                min_value=1000,
                max_value=20000,
                value=5000
            )

        with col3:
            companies_worked = st.number_input(
                "Companies Previously Worked",
                min_value=0,
                max_value=9,
                value=2
            )

        col1, col2 = st.columns(2)

        with col1:
            total_working_years = st.number_input(
                "Total Working Years",
                min_value=0,
                max_value=40,
                value=5
            )

        with col2:
            years_at_company = st.number_input(
                "Years At Company",
                min_value=0,
                max_value=40,
                value=3
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            years_current_role = st.number_input(
                "Years In Current Role",
                min_value=0,
                max_value=18,
                value=2
            )

        with col2:
            years_promotion = st.number_input(
                "Years Since Last Promotion",
                min_value=0,
                max_value=15,
                value=1
            )

        with col3:
            years_manager = st.number_input(
                "Years With Current Manager",
                min_value=0,
                max_value=17,
                value=2
            )

        st.divider()

        # WORK ENVIRONMENT

        st.markdown(
            '<div class="section-heading">'
            '🏢 Work Environment & Satisfaction</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            overtime = st.selectbox(
                "OverTime", ["No", "Yes"]
            )

        with col2:
            job_involvement = st.selectbox(
                "Job Involvement", [1, 2, 3, 4]
            )

        with col3:
            job_satisfaction = st.selectbox(
                "Job Satisfaction", [1, 2, 3, 4]
            )

        col1, col2 = st.columns(2)

        with col1:
            environment_satisfaction = st.selectbox(
                "Environment Satisfaction", [1, 2, 3, 4]
            )

        with col2:
            relationship_satisfaction = st.selectbox(
                "Relationship Satisfaction", [1, 2, 3, 4]
            )

        work_life_balance = st.selectbox(
            "Work Life Balance", [1, 2, 3, 4]
        )

        st.caption(
            "Satisfaction ratings use the dataset's 1–4 scale."
        )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Generate Prediction",
            use_container_width=True,
            type="primary"
        )

    # ======================================
    # PREDICTION RESULTS
    # ======================================

    if submitted:

        employee_data = pd.DataFrame([{
            "Age": age,
            "Education": education,
            "EducationField": education_field,
            "DistanceFromHome": distance,
            "Department": department,
            "JobRole": job_role,
            "BusinessTravel": business_travel,
            "JobLevel": job_level,
            "MonthlyIncome": monthly_income,
            "NumCompaniesWorked": companies_worked,
            "TotalWorkingYears": total_working_years,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_current_role,
            "YearsSinceLastPromotion": years_promotion,
            "YearsWithCurrManager": years_manager,
            "OverTime": overtime,
            "JobInvolvement": job_involvement,
            "JobSatisfaction": job_satisfaction,
            "EnvironmentSatisfaction": environment_satisfaction,
            "RelationshipSatisfaction": relationship_satisfaction,
            "WorkLifeBalance": work_life_balance
        }])

        probability = model.predict_proba(
            employee_data
        )[0][1]

        prediction = int(probability >= threshold)

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Attrition Probability Score",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.0f}%"
            )

        st.progress(float(probability))

        if prediction == 1:

            st.warning(
                "Potential Attrition — the model predicted "
                "the class Attrition = Yes."
            )

        else:

            st.success(
                "Potential Retention — the model predicted "
                "the class Attrition = No."
            )

        with st.expander("View submitted employee information"):

            st.dataframe(
                employee_data.T.rename(
                    columns={0: "Submitted Value"}
                ),
                use_container_width=True
            )

        st.caption(
            "The displayed probability is a model score, not a "
            "calibrated estimate of actual departure risk. "
            "This educational model must not be used for "
            "employment decisions."
        )

    else:

        st.info(
            "Enter the employee information and click "
            "'Generate Prediction' to view results."
        )
