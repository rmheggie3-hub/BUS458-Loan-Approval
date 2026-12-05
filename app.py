
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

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

if st.button(
    "Analyze Application",
    type="primary",
    use_container_width=True
):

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
