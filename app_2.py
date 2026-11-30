from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


@st.cache_resource # A decorator
def load_artifacts():
    """Load the trained model and fitted preprocessing objects once."""
    model = joblib.load(ARTIFACT_DIR / "best_model.joblib")
    preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    label_encoder = joblib.load(ARTIFACT_DIR / "label_encoder.joblib")
    metadata = joblib.load(ARTIFACT_DIR / "metadata.joblib")
    return model, preprocessor, label_encoder, metadata


# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Chinedu's AI Loan Approval Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

/* ---------- Background ---------- */

.stApp{

background:
linear-gradient(rgba(7,12,35,.88),rgba(7,12,35,.88)),
url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=2000&q=80");

background-size:cover;
background-position:center;
background-repeat:no-repeat;
background-attachment:fixed;

}


/* ---------- Hide Streamlit ---------- */

header{
    background: transparent;
}

footer{
visibility:transparent;
}


/* ---------- Main Container ---------- */

.block-container{

padding-top:2rem;

padding-bottom:2rem;

}


/* ---------- Title ---------- */

h1{

/* ---------- Headings ---------- */

h2,
h3,
h4,
h5,
h6 {
    color: white !important;
    font-weight: 700 !important;
}

color:white !important;

font-size:46px !important;

font-weight:800;

}


/* ---------- Paragraph ---------- */

p{

color:#d8e6ff !important;

}


/* ---------- Cards ---------- */

.card{

background:rgba(255,255,255,.08);

padding:22px;

border-radius:18px;

backdrop-filter:blur(14px);

border:1px solid rgba(255,255,255,.15);

margin-bottom:20px;

}


/* ---------- Inputs ---------- */

.stNumberInput input{

background:white;

color:black;

border-radius:12px;

}

.stSelectbox div[data-baseweb="select"]{

background:white;

border-radius:12px;

}


/* ---------- Button ---------- */

.stButton button{

background:linear-gradient(90deg,#2563EB,#06B6D4);

color:white;

border:none;

font-weight:bold;

height:55px;

border-radius:12px;

width:100%;

font-size:18px;

}

.stButton button:hover{

transform:scale(1.02);

transition:.3s;

box-shadow:0 0 18px rgba(37,99,235,.6);

}


/* ---------- Sidebar ---------- */

section[data-testid="stSidebar"]{

background:#081425;

}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

# =========================
# LOAD MODEL ARTIFACTS
# =========================

try:
    model, preprocessor, label_encoder, metadata = load_artifacts()

except FileNotFoundError as e:
    st.error(
        f"""
        Missing model file:

        {e}

        Make sure the following files exist inside the artifacts folder:

        • best_model.joblib
        • preprocessor.joblib
        • label_encoder.joblib
        • metadata.joblib
        """
    )
    st.stop()


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.image(
        "https://img.icons8.com/fluency/96/artificial-intelligence.png",
        width=90
    )

    st.title("Model Dashboard")

    st.metric(
        "Classifier",
        metadata["best_model_name"]
    )
    st.metric(
    "Test Accuracy",
    f"{metadata['test_accuracy']:.2%}"
    )


    st.markdown("---")

    st.info(
        """
This application predicts whether a loan applicant is **Approved** or **Rejected**
using a trained Machine Learning model.
"""
    )



# =========================
# HEADER
# =========================

st.markdown("""
<div class="card">

<h1>
🤖 Loan Approval Prediction App
</h1>

<p>
Predict whether a loan application is likely to be approved based on financial and demographic information.
Fill in the details below and click
<b>"Make Prediction"</b>.
</p>

</div>
""", unsafe_allow_html=True)


# =========================
# TWO COLUMNS
# =========================

left,right = st.columns([2.2,1])


# ===========================
# LEFT COLUMN (FORM)
# ===========================

with left:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.markdown(
    "<h2 style='color:white; font-weight:700;'>📋 Applicant Details</h2>",
    unsafe_allow_html=True
)

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=65,
                value=35,
                step=1,
            )

            
            monthly_income = st.number_input(
                "Monthly Income ($)",
                min_value=1200.0,
                max_value=8000.0,
                value=3500.0,
                step=100.0,
            )

            loan_amount = st.number_input(
            "Loan Amount Requested ($)",
            min_value=500.0,
            max_value=100000.0,
            value=10000.0,
            step=500.0,
            )

            employment_type = st.selectbox(
                "Employment Type",
                ["Permanent", "Self-employed", "Contract"]
            )

        with col2:

            credit_score = st.number_input(
                "Credit Score",
                min_value=350,
                max_value=850,
                value=650,
                step=1,
            )

            residence_type = st.selectbox(
                "Residence Type",
                ["Owner", "Rented", "Family"]
            )

        submitted = st.form_submit_button(
            "🚀 Make Prediction",
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

# ===========================
# RIGHT COLUMN
# ===========================

with right:

    st.markdown("""
    <div class="card">

    <h3 style="color:white;">⚙️ How It Works</h3>

    <p>

    ✔ Standardizes numeric values<br>
    ✔ Encodes categorical variables<br>
    ✔ Applies trained ML classifier<br>
    ✔ Returns prediction probabilities

    </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("""

    <div class="card">

    <h3 style="color:white;">💡 Quick Tips</h3>

    <p>

    • Higher credit scores generally improve approval chances.<br>
    • Monthly income is considered alongside employment type.<br>
    • Try different values to observe how the model responds.

    </p>

    </div>

    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">

    <h3 style="color:white;">
    📈 About the Model
    </h3>

    <p>

    Algorithm:
    Logistic Regression

    Task:
    Binary Classification

    Output:
    Approved / Rejected

    </p>

    </div>
    """,unsafe_allow_html=True)

# ===========================
# PREDICTION
# ===========================

if submitted:

    with st.spinner("Analyzing loan application..."):

        # Create DataFrame from user inputs
        user_input = pd.DataFrame({
            "age": [age],
            "monthly_income": [monthly_income],
            "loan_amount": [loan_amount],
            "credit_score": [credit_score],
            "employment_type": [employment_type],
            "residence_type": [residence_type],
        })

        # Preprocess the input
        processed_input = preprocessor.transform(user_input)

        # Make prediction
        encoded_prediction = model.predict(processed_input)
        predicted_class = label_encoder.inverse_transform(
            encoded_prediction
        )[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(processed_input)[0]
        confidence = max(probabilities)

    # ===========================
    # Prediction Result
    # ===========================

    st.markdown("---")
    st.markdown(
        "<h2 style='color:white;'>🎯 Prediction Result</h2>",
        unsafe_allow_html=True
    )

    if predicted_class == "Approved":
        st.success(
            f"✅ Loan application is predicted to be **{predicted_class}**"
        )
        st.balloons()

    else:
        st.error(
            f"❌ Loan application is predicted to be **{predicted_class}**"
        )

    # ===========================
    # Decision Summary
    # ===========================

    st.markdown("### 📋 Decision Summary")

    reasons = []

    if credit_score >= 700:
        reasons.append("✅ Strong credit score")
    else:
        reasons.append("❌ Credit score is below the preferred range")

    if monthly_income >= 3000:
        reasons.append("✅ Monthly income is sufficient")
    else:
        reasons.append("❌ Monthly income is relatively low")

    if loan_amount <= monthly_income * 12:
        reasons.append("✅ Requested loan amount is affordable")
    else:
        reasons.append("❌ Requested loan amount is high relative to annual income")

    if employment_type == "Permanent":
        reasons.append("✅ Stable employment")
    else:
        reasons.append("⚠ Employment income may be less stable")

    if residence_type == "Owner":
        reasons.append("✅ Home ownership strengthens the application")

    for reason in reasons:
        st.write(reason)

    # ===========================
    # Confidence
    # ===========================

    st.markdown("### 📊 Prediction Confidence")

    st.progress(confidence)

    st.write(f"Confidence: **{confidence:.2%}**")

    # ===========================
    # Probability Table
    # ===========================

    probability_table = pd.DataFrame({
        "Class": label_encoder.classes_,
        "Probability (%)": [round(p * 100, 2) for p in probabilities]
    })

    st.dataframe(
        probability_table,
        use_container_width=True,
        hide_index=True
    )

    # ===========================
    # Submitted Applicant Information
    # ===========================

    with st.expander("📂 Submitted Applicant Information"):

        st.dataframe(
            user_input,
            use_container_width=True,
            hide_index=True
        )