import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

from openai import OpenAI
import json
import hmac

# --------------------------------------------------
# AI REPORT GENERATION
# --------------------------------------------------

def generate_ai_report(assessment):

    client = OpenAI(
        api_key=st.secrets["OPENAI_API_KEY"],
        max_retries=0,
        timeout=60.0
    )

    prompt = f"""
    You are an educational underwriting assistant
    for a university business analytics case study.

    Generate a concise, professional assessment
    using the supplied hypothetical model results.

    Include the following sections:

    1. Financial Profile
    Summarize the financial metrics provided.

    2. Loan Approval Prediction
    Explain the classification model's output.
    Distinguish the classification score from
    a calibrated approval probability.

    3. Lender Optimization
    Summarize the routing model's recommendation
    and explain the expected payout calculation.

    4. Additional Review Considerations
    Summarize the supplied review items and
    identify information that requires verification.

    5. Limitations
    Explain that these results are hypothetical
    and that predicting loan approval is not
    equivalent to predicting loan default.

    Requirements:
    - Use only the supplied information.
    - Do not invent statistics or probabilities.
    - Do not change the trained model's predictions.
    - Do not issue actual lending decisions.
    - Keep the report under 250 words.
    - Use clear, professional language.

    Assessment data:

    {json.dumps(assessment, default=str)}
    """

    response = client.responses.create(
        model="gpt-6-luna",
        input=prompt,
        max_output_tokens=600,
        store=False
    )

    return response.output_text

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Loan Approval & Lender Optimization",
    page_icon="🏦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# --------------------------------------------------
# 2. LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    with open(BASE_DIR / "my_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open(BASE_DIR / "preprocessing.pkl", "rb") as file:
        prep = pickle.load(file)

    with open(BASE_DIR / "routing_model.pkl", "rb") as file:
        routing_model = pickle.load(file)

    return model, prep, routing_model


model, prep, routing_model = load_models()


# --------------------------------------------------
# 3. PREPROCESS APPLICANT INFORMATION
# --------------------------------------------------

def prepare_input(applicant):

    # Create dataframe
    data = pd.DataFrame([applicant])

    # Match original feature order
    data = data.reindex(
        columns=prep["raw_features"]
    )

    # Numerical imputation
    numeric_cols = prep["numeric_impute_cols"]

    data[numeric_cols] = (
        prep["numeric_imputer"].transform(
            data[numeric_cols]
        )
    )

    # Categorical imputation
    categorical_cols = prep["categorical_impute_cols"]

    data[categorical_cols] = (
        prep["categorical_imputer"].transform(
            data[categorical_cols]
        )
    )

    # Preserve original categorical levels
    for col, categories in prep["categorical_options"].items():

        data[col] = pd.Categorical(
            data[col],
            categories=categories
        )

    # Dummy encoding
    encoded = pd.get_dummies(
        data,
        columns=list(
            prep["categorical_options"].keys()
        ),
        drop_first=True,
        dtype=int
    )

    # Match training feature order
    encoded = encoded.reindex(
        columns=prep["encoded_features"],
        fill_value=0
    )

    return encoded

# --------------------------------------------------
# FINANCIAL ASSESSMENT TOOL
# --------------------------------------------------

def assess_financial_profile(applicant):

    income = applicant["Monthly_Gross_Income"]

    housing = applicant["Monthly_Housing_Payment"]

    requested_amount = applicant["Requested_Loan_Amount"]

    if income > 0:

        housing_ratio = housing / income

        annual_income = income * 12

        loan_income_ratio = (
            requested_amount / annual_income
        )

    else:

        housing_ratio = None

        annual_income = None

        loan_income_ratio = None

    return {
        "Annual Income": annual_income,
        "Housing-to-Income Ratio": housing_ratio,
        "Loan-to-Annual-Income Ratio": loan_income_ratio
    }

# --------------------------------------------------
# UNDERWRITING ASSESSMENT TOOL
# --------------------------------------------------

def underwriting_agent(
    applicant,
    prediction,
    score,
    results_df
):

    financial = assess_financial_profile(applicant)

    best = results_df.loc[
        results_df["Expected Payout"].idxmax()
    ]

    review_items = []

    if applicant["FICO_score"] < 580:

        review_items.append(
            "Review the applicant's credit history."
        )

    housing_ratio = financial[
        "Housing-to-Income Ratio"
    ]

    if (
        housing_ratio is not None
        and housing_ratio > 0.35
    ):

        review_items.append(
            "Review housing expenses relative "
            "to reported income."
        )

    if applicant["Ever_Bankrupt_or_Foreclose"] == 1:

        review_items.append(
            "Review previous bankruptcy or foreclosure."
        )

    if applicant["Monthly_Gross_Income"] <= 0:

        review_items.append(
            "Verify reported monthly income."
        )

    if applicant["Employment_Sector"] == "Unknown":

        review_items.append(
            "Request additional employment information."
        )

    if abs(score - 0.50) < 0.10:

        review_items.append(
            "The model score is close to the "
            "classification threshold."
        )

    return {
        "Predicted Outcome":
            "Approved" if prediction == 1 else "Denied",

        "Classification Score":
            score,

        "Recommended Lender":
            best["Lender"],

        "Estimated Approval Probability":
            best["Approval Probability"],

        "Expected Payout":
            best["Expected Payout"],

        "Financial Metrics":
            financial,

        "Review Items":
            review_items
    }

# --------------------------------------------------
# 4. APPLICATION TITLE
# --------------------------------------------------

st.title("Loan Approval & Lender Optimization Tool")

st.write(
    "Predict loan approval and identify the lender "
    "that maximizes estimated expected revenue."
)

st.caption(
    "BUS 458 Final Case Study | "
    "Educational demonstration using hypothetical applicants"
)

st.warning(
    "Do not enter real customer information. "
    "This application is not intended to make "
    "actual lending decisions."
)

st.divider()


# --------------------------------------------------
# 5. APPLICANT INFORMATION
# --------------------------------------------------

st.header("Applicant Information")

col1, col2 = st.columns(2)

with col1:

    fico = st.number_input(
        "FICO Score",
        min_value=300,
        max_value=850,
        value=650,
        step=1
    )

    requested_amount = st.number_input(
        "Requested Loan Amount ($)",
        min_value=5000.0,
        max_value=2500000.0,
        value=25000.0,
        step=1000.0
    )

    income = st.number_input(
        "Monthly Gross Income ($)",
        min_value=0.0,
        value=5000.0,
        step=100.0
    )

    housing = st.number_input(
        "Monthly Housing Payment ($)",
        min_value=0.0,
        value=1500.0,
        step=100.0
    )

with col2:

    reason = st.selectbox(
        "Loan Purpose",
        prep["categorical_options"]["Reason"]
    )

    employment_status = st.selectbox(
        "Employment Status",
        prep["categorical_options"]["Employment_Status"]
    )

    employment_sector = st.selectbox(
        "Employment Sector",
        prep["categorical_options"]["Employment_Sector"]
    )

    bankruptcy = st.selectbox(
        "Previous Bankruptcy or Foreclosure",
        ["No", "Yes"]
    )

    lender = st.selectbox(
        "Current Lender",
        ["A", "B", "C"]
    )


# --------------------------------------------------
# 6. CREATE APPLICANT DATAFRAME
# --------------------------------------------------

applicant = {
    "Reason": reason,
    "Requested_Loan_Amount": requested_amount,
    "FICO_score": fico,
    "Employment_Status": employment_status,
    "Employment_Sector": employment_sector,
    "Monthly_Gross_Income": income,
    "Monthly_Housing_Payment": housing,
    "Ever_Bankrupt_or_Foreclose": int(bankruptcy == "Yes"),
    "Lender": lender
}


# --------------------------------------------------
# 7. GENERATE APPROVAL PREDICTION
# --------------------------------------------------

# Store application analysis in session state

if "analysis_complete" not in st.session_state:
    st.session_state["analysis_complete"] = False

if st.button(
    "Analyze Application",
    type="primary",
    use_container_width=True
):

    st.session_state["analysis_complete"] = True

    st.session_state["analyzed_applicant"] = applicant.copy()

    st.session_state.pop("ai_report", None)


if st.session_state["analysis_complete"]:

    applicant = st.session_state["analyzed_applicant"].copy()

    lender = applicant["Lender"]

    model_input = prepare_input(applicant)

    score = model.predict_proba(
        model_input
    )[0, 1]

    prediction = int(
        score >= prep["threshold"]
    )

    st.divider()

    st.header("Loan Approval Prediction")

    metric1, metric2 = st.columns(2)

    metric1.metric(
        "Predicted Outcome",
        "Approved" if prediction == 1 else "Denied"
    )

    metric2.metric(
        "Classification Score",
        f"{score:.2%}"
    )

    st.caption(
        f"Model: {prep['model_name']} | "
        f"Classification Threshold: {prep['threshold']:.2f}"
    )

    st.caption(
        "The classification score is generated by "
        "a class-weighted model and should not be "
        "interpreted as a calibrated probability."
    )


    # --------------------------------------------------
    # 8. LENDER ROUTING
    # --------------------------------------------------

    payouts = {
        "A": 250,
        "B": 350,
        "C": 150
    }

    results = []

    for lender_name, payout in payouts.items():

        simulated = applicant.copy()

        simulated["Lender"] = lender_name

        simulated_input = prepare_input(simulated)

        probability = routing_model.predict_proba(
            simulated_input
        )[0, 1]

        results.append({
            "Lender": lender_name,
            "Approval Probability": probability,
            "Payout": payout,
            "Expected Payout": probability * payout
        })

    results_df = pd.DataFrame(results)

    best = results_df.loc[
        results_df["Expected Payout"].idxmax()
    ]

    current = results_df.loc[
        results_df["Lender"] == lender
    ].iloc[0]

    improvement = (
        best["Expected Payout"] -
        current["Expected Payout"]
    )


    # --------------------------------------------------
    # 9. DISPLAY LENDER COMPARISON
    # --------------------------------------------------

    st.divider()

    st.header("Lender Optimization")

    st.dataframe(
        results_df.style.format({
            "Approval Probability": "{:.2%}",
            "Payout": "${:,.2f}",
            "Expected Payout": "${:,.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        results_df.set_index(
            "Lender"
        )["Expected Payout"]
    )

    st.success(
        f"Recommended Lender: {best['Lender']}"
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Current Expected Payout",
        f"${current['Expected Payout']:,.2f}"
    )

    metric2.metric(
        "Maximum Expected Payout",
        f"${best['Expected Payout']:,.2f}"
    )

    metric3.metric(
        "Potential Revenue Improvement",
        f"${improvement:,.2f}"
    )

    st.info(
        "Expected payout is calculated by multiplying "
        "the estimated approval probability by the "
        "lender's payout per approved application."
    )

    st.caption(
        "Alternative lender outcomes are hypothetical "
        "model estimates and are not guaranteed."
    )

    # --------------------------------------------------
    # 10. CREDIT RISK UNDERWRITING AGENT
    # --------------------------------------------------

    st.divider()

    st.header("Credit Risk Underwriting Agent")

    st.write(
        "Automated assessment based on the applicant's "
        "financial information and trained model outputs."
    )

    assessment = underwriting_agent(
        applicant,
        prediction,
        score,
        results_df
    )

    financial = assessment["Financial Metrics"]

    st.subheader("Financial Profile")

    metric1, metric2, metric3 = st.columns(3)

    annual_income = financial["Annual Income"]

    housing_ratio = financial["Housing-to-Income Ratio"]

    loan_ratio = financial["Loan-to-Annual-Income Ratio"]

    metric1.metric(
        "Annual Gross Income",
        f"${annual_income:,.2f}"
        if annual_income is not None
        else "Unavailable"
    )

    metric2.metric(
        "Housing-to-Income Ratio",
        f"{housing_ratio:.2%}"
        if housing_ratio is not None
        else "Unavailable"
    )

    metric3.metric(
        "Loan-to-Annual-Income Ratio",
        f"{loan_ratio:.2%}"
        if loan_ratio is not None
        else "Unavailable"
    )

    st.subheader("Underwriting Summary")

    st.write(
        f"**Predicted Outcome:** "
        f"{assessment['Predicted Outcome']}"
    )

    st.write(
        f"**Classification Score:** "
        f"{assessment['Classification Score']:.2%}"
    )

    st.write(
        f"**Recommended Lender:** "
        f"{assessment['Recommended Lender']}"
    )

    st.write(
        f"**Estimated Approval Probability:** "
        f"{assessment['Estimated Approval Probability']:.2%}"
    )

    st.write(
        f"**Expected Payout:** "
        f"${assessment['Expected Payout']:,.2f}"
    )

    st.subheader("Additional Review Considerations")

    if assessment["Review Items"]:

        for item in assessment["Review Items"]:

            st.warning(item)

    else:

        st.info(
            "No additional review items were triggered "
            "by the demonstration rules."
        )

    st.subheader("Limitations")

    st.write(
        "This assessment is based on historical "
        "loan approval patterns. It does not predict "
        "loan repayment or default and should not "
        "be used to make actual lending decisions."
    )

    st.caption(
        "Review thresholds are illustrative rather "
        "than learned model decision rules."
    )

    # --------------------------------------------------
    # 11. AI-GENERATED UNDERWRITING ASSESSMENT
    # --------------------------------------------------

    st.divider()

    st.header("AI-Generated Underwriting Assessment")

    st.write(
        "Generate a professional narrative assessment "
        "based on the trained model results, financial "
        "metrics, and lender optimization analysis."
    )

    st.caption(
        "This optional feature uses generative AI "
        "and is restricted to authorized users."
    )

    if (
        "OPENAI_API_KEY" not in st.secrets
        or "AI_REPORT_PASSWORD" not in st.secrets
    ):

        st.info(
            "AI report generation is currently unavailable. "
            "All standard analysis tools remain available."
        )

    else:

        password = st.text_input(
            "Enter AI report access password",
            type="password"
        )

        authorized = hmac.compare_digest(
            password.encode("utf-8"),
            str(
                st.secrets["AI_REPORT_PASSWORD"]
            ).encode("utf-8")
        )

        if authorized:

            st.success("AI report access authorized.")

            if st.button(
                "Generate AI Assessment",
                type="primary",
                disabled="ai_report" in st.session_state
            ):

                try:

                    with st.spinner(
                        "Generating underwriting assessment..."
                    ):

                        st.session_state["ai_report"] = (
                            generate_ai_report(assessment)
                        )

                except Exception:

                    st.error(
                        "The AI assessment could not be "
                        "generated. Please try again later. "
                        "The standard analysis remains available."
                    )

            if "ai_report" in st.session_state:

                st.markdown(
                    st.session_state["ai_report"]
                )

                st.download_button(
                    label="Download AI Assessment",
                    data=st.session_state["ai_report"],
                    file_name="underwriting_assessment.txt",
                    mime="text/plain"
                )

        elif password:

            st.error("Incorrect access password.")

        else:

            st.info(
                "Enter the access password to enable "
                "AI-generated assessments."
            )
