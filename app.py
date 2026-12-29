
import streamlit as st
import pandas as pd
import json
from datetime import datetime
from google import genai

st.set_page_config(
    page_title="Credit Card Fraud Risk Monitor",
    page_icon="💳",
    layout="wide"
)

# ---------- Theme ----------
st.markdown("""
<style>
:root {
    --ink:#14233b;
    --muted:#64748b;
    --page:#f3f7fc;
}
.stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background:var(--page);
}
.block-container {
    padding-top:1.7rem;
    padding-bottom:3rem;
    max-width:1400px;
}
[data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] .stMarkdown p,
[data-testid="stMain"] .stMarkdown li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stMetricLabel"],
[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color:var(--ink) !important;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color:var(--muted) !important;
}
.hero {
    background:linear-gradient(115deg,#0b1f3a 0%,#153e69 58%,#087eaa 100%);
    color:#fff;
    padding:30px 34px;
    border:1px solid rgba(255,255,255,.16);
    border-radius:22px;
    margin-bottom:25px;
    box-shadow:0 14px 34px rgba(16,37,68,.15);
    position:relative;
    overflow:hidden;
    animation:hero-in .65s ease-out both;
}
.hero:after {
    content:"";
    position:absolute;
    width:230px;
    height:230px;
    right:-65px;
    top:-105px;
    border:1px solid rgba(255,255,255,.16);
    border-radius:50%;
    box-shadow:0 0 0 24px rgba(255,255,255,.035),
               0 0 0 50px rgba(255,255,255,.025);
    pointer-events:none;
}
.hero h1 {
    color:#fff !important;
    margin:0;
    font-size:2.15rem;
    letter-spacing:-.6px;
}
.hero p {
    color:#dbeafe !important;
    margin:9px 0 0;
    font-size:1rem;
}
@keyframes hero-in {
    from {opacity:0;transform:translateY(8px)}
    to {opacity:1;transform:translateY(0)}
}
[data-testid="stMetric"] {
    background:#fff;
    border:1px solid #e2eaf4;
    padding:17px 18px;
    border-radius:17px;
    box-shadow:0 5px 16px rgba(15,35,65,.045);
    transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease;
    animation:card-in .5s ease-out both;
}
[data-testid="stMetric"]:hover {
    transform:translateY(-4px);
    border-color:#9cc9f4;
    box-shadow:0 12px 25px rgba(37,99,235,.11);
}
@keyframes card-in {
    from {opacity:0;transform:translateY(7px)}
    to {opacity:1;transform:translateY(0)}
}
[data-testid="stMetricLabel"] p {
    color:#64748b !important;
    font-weight:600;
}
[data-testid="stMetricValue"] {
    color:#102544 !important;
    font-weight:750;
}
[data-testid="stDataFrame"] {
    background:#fff;
    border:1px solid #e2eaf4;
    border-radius:14px;
}
[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] {
    background:#fff;
    color:#14233b !important;
    border-radius:10px;
}
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
    border-radius:10px;
    font-weight:650;
    transition:transform .18s ease,box-shadow .18s ease;
}
[data-testid="stButton"] button:hover,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    transform:translateY(-2px);
    box-shadow:0 7px 16px rgba(37,99,235,.15);
}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0d1b2f 0%,#142b49 100%);
}
[data-testid="stSidebar"] * {
    color:#f8fafc;
}
[data-testid="stSidebar"] input {
    color:#14233b !important;
    background:#fff !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color:#cbd8e8 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding-top:3px;
    padding-bottom:3px;
}
@media (prefers-reduced-motion:reduce) {
    *,*::before,*::after {
        animation-duration:.01ms !important;
        transition-duration:.01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []


# ---------- Risk Scoring ----------
def score_transaction(
    amount, country_match, known_device,
    rapid_attempts, unusual_time
):
    score = 0
    reasons = []

    if amount >= 100000:
        score += 35
        reasons.append("Very high transaction amount")
    elif amount >= 50000:
        score += 20
        reasons.append("Higher-than-usual transaction amount")

    if not country_match:
        score += 25
        reasons.append(
            "Transaction country differs from the cardholder's usual country"
        )

    if not known_device:
        score += 20
        reasons.append("Unrecognized device")

    if rapid_attempts:
        score += 15
        reasons.append(
            "Multiple attempts detected in a short period"
        )

    if unusual_time:
        score += 10
        reasons.append(
            "Transaction occurred at an unusual time"
        )

    score = min(score, 100)

    level = (
        "High" if score >= 60
        else ("Medium" if score >= 30 else "Low")
    )

    return score, level, reasons


# ---------- Gemini LLM Explanation ----------
def get_llm_explanation(
    api_key, transaction, score, level, reasons
):
    if not api_key:
        return (
            "LLM explanation is not connected yet. "
            "Add your Gemini API key in the sidebar to enable "
            "AI-generated analysis. "
            "The risk score shown above is produced by "
            "the project's demonstration rules."
        )

    prompt = f"""You are a careful financial fraud-risk assistant
for an educational demonstration.

Analyze this transaction using only the supplied information.
Do not claim fraud is confirmed.

Transaction: {json.dumps(transaction)}
Risk score: {score}/100
Risk level: {level}
Signals: {reasons}

Write:
1. A short plain-English explanation.
2. Why the signals matter.
3. Three sensible next steps for a bank analyst.
4. A reminder that this is a screening result,
   not proof of fraud.

Keep it concise and suitable for a student presentation."""

    try:
        client = genai.Client(api_key=api_key)

        # Updated Gemini model
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return response.text or "The AI did not return an explanation."

    except Exception as e:
        return (
            "Could not contact the LLM. "
            "Check the API key, model availability and internet connection. "
            f"Technical message: {e}"
        )


# ---------- Display Transaction Result ----------
def show_result(transaction, api_key):

    score, level, reasons = score_transaction(
        float(transaction["amount"]),
        bool(transaction["country_match"]),
        bool(transaction["known_device"]),
        bool(transaction["rapid_attempts"]),
        bool(transaction["unusual_time"])
    )

    st.markdown("### Risk assessment")

    c1, c2, c3 = st.columns(3)

    c1.metric("Risk score", f"{score}/100")
    c2.metric("Risk level", level)
    c3.metric("Signals detected", len(reasons))

    st.progress(score / 100)

    if level == "High":
        st.error("High risk — review this transaction immediately.")
    elif level == "Medium":
        st.warning(
            "Medium risk — additional verification is recommended."
        )
    else:
        st.success(
            "Low risk — no major warning signals detected."
        )

    if reasons:
        st.markdown("**Detected signals**")
        for reason in reasons:
            st.write("• " + reason)
    else:
        st.write(
            "No warning signals were detected by the demo rules."
        )

    with st.spinner("Preparing AI explanation..."):
        explanation = get_llm_explanation(
            api_key, transaction, score, level, reasons
        )

    st.markdown("### LLM analysis")
    st.markdown(explanation)

    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Amount": float(transaction["amount"]),
        "Risk Score": score,
        "Risk Level": level,
        "Signals": len(reasons)
    })

    return score, level


# ---------- Sidebar ----------
with st.sidebar:

    st.title("💳 Fraud Monitor")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Check Transaction",
            "CSV Analysis",
            "About Project"
        ]
    )

    st.divider()

    st.subheader("LLM connection")

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        help="Enter your Gemini API key to activate AI explanations."
    )

    st.caption(
        "Without a key, the risk checker still works in demo mode, "
        "but AI-generated explanations are disabled."
    )

    st.caption(
        "Educational demonstration only. "
        "Do not enter real card numbers or sensitive customer data."
    )


# ---------- Header ----------
st.markdown("""
<div class="hero">
<h1>💳 Credit Card Fraud Risk Monitor</h1>
<p>AI-assisted transaction screening • Risk insights • CSV analysis</p>
</div>
""", unsafe_allow_html=True)


# ---------- Dashboard ----------
if page == "Dashboard":

    st.subheader("Overview dashboard")

    history = pd.DataFrame(st.session_state.history)

    total = len(history)

    high = (
        int((history["Risk Level"] == "High").sum())
        if total else 0
    )

    medium = (
        int((history["Risk Level"] == "Medium").sum())
        if total else 0
    )

    low = (
        int((history["Risk Level"] == "Low").sum())
        if total else 0
    )

    a, b, c, d = st.columns(4)

    a.metric("Transactions checked", total)
    b.metric("High risk", high)
    c.metric("Medium risk", medium)
    d.metric("Low risk", low)

    st.markdown("### How the system works")

    x, y, z = st.columns(3)

    x.markdown(
        "**1. Input**\n\n"
        "Enter transaction details or upload a CSV file."
    )

    y.markdown(
        "**2. Risk screening**\n\n"
        "The demo scoring engine checks warning signals."
    )

    z.markdown(
        "**3. LLM explanation**\n\n"
        "Gemini explains the result in simple language "
        "and suggests next steps."
    )

    st.markdown("### Recent checks")

    if total:
        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "No transactions checked yet. "
            "Open Check Transaction to try the live demo."
        )

    st.caption(
        "The risk score is generated by demonstration rules. "
        "The LLM explains the result; it does not independently "
        "verify a transaction."
    )


# ---------- Individual Transaction ----------
elif page == "Check Transaction":

    st.subheader("Check an individual transaction")

    st.write(
        "Use sample information to demonstrate "
        "how the fraud-risk screening works."
    )

    with st.form("transaction_form"):

        left, right = st.columns(2)

        with left:

            tx_id = st.text_input(
                "Transaction ID",
                "TXN-1001"
            )

            amount = st.number_input(
                "Transaction amount (PKR)",
                min_value=0.0,
                value=85000.0,
                step=500.0
            )

            country_match = (
                st.selectbox(
                    "Transaction in usual country?",
                    ["Yes", "No"]
                ) == "Yes"
            )

        with right:

            known_device = (
                st.selectbox(
                    "Known device?",
                    ["Yes", "No"]
                ) == "Yes"
            )

            rapid_attempts = (
                st.selectbox(
                    "Multiple attempts in a short time?",
                    ["No", "Yes"]
                ) == "Yes"
            )

            unusual_time = (
                st.selectbox(
                    "Unusual transaction time?",
                    ["No", "Yes"]
                ) == "Yes"
            )

        submitted = st.form_submit_button(
            "🔍 Analyze transaction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        transaction = {
            "transaction_id": tx_id,
            "amount": amount,
            "country_match": country_match,
            "known_device": known_device,
            "rapid_attempts": rapid_attempts,
            "unusual_time": unusual_time
        }

        show_result(transaction, api_key)


# ---------- CSV Analysis ----------
elif page == "CSV Analysis":

    st.subheader("Analyze transactions from a CSV file")

    st.write(
        "Upload a CSV containing the required columns. "
        "A sample file is available to download."
    )

    sample = pd.DataFrame([
        {
            "transaction_id": "TXN-101",
            "amount": 1200,
            "country_match": True,
            "known_device": True,
            "rapid_attempts": False,
            "unusual_time": False
        },
        {
            "transaction_id": "TXN-102",
            "amount": 95000,
            "country_match": False,
            "known_device": False,
            "rapid_attempts": True,
            "unusual_time": True
        },
        {
            "transaction_id": "TXN-103",
            "amount": 22000,
            "country_match": True,
            "known_device": False,
            "rapid_attempts": False,
            "unusual_time": False
        }
    ])

    st.download_button(
        "⬇️ Download sample CSV",
        sample.to_csv(index=False),
        "sample_transactions.csv",
        "text/csv"
    )

    uploaded = st.file_uploader(
        "Upload transactions CSV",
        type=["csv"]
    )

    if uploaded:

        try:

            df = pd.read_csv(uploaded)

            required = [
                "transaction_id",
                "amount",
                "country_match",
                "known_device",
                "rapid_attempts",
                "unusual_time"
            ]

            missing = [
                col for col in required
                if col not in df.columns
            ]

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            else:

                if len(df) > 5000:

                    st.warning(
                        "For this classroom demo, "
                        "only the first 5,000 rows are analyzed."
                    )

                    df = df.head(5000)

                results = []

                def truth(value):
                    return str(value).strip().lower() in [
                        "true", "1", "yes", "y"
                    ]

                for _, row in df.iterrows():

                    score, level, reasons = score_transaction(
                        float(row["amount"]),
                        truth(row["country_match"]),
                        truth(row["known_device"]),
                        truth(row["rapid_attempts"]),
                        truth(row["unusual_time"])
                    )

                    results.append({
                        "Transaction ID": row["transaction_id"],
                        "Amount (PKR)": row["amount"],
                        "Risk Score": score,
                        "Risk Level": level,
                        "Signals": len(reasons),
                        "Explanation": (
                            "; ".join(reasons)
                            if reasons else "No major signals"
                        )
                    })

                result_df = pd.DataFrame(results)

                st.success(
                    f"Analyzed {len(result_df)} transactions."
                )

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ Download analysis report",
                    result_df.to_csv(index=False),
                    "fraud_risk_report.csv",
                    "text/csv"
                )

                st.bar_chart(
                    result_df["Risk Level"].value_counts()
                )

                st.info(
                    "The LLM is used for natural-language explanations "
                    "in the individual transaction screen. "
                    "CSV results use the fast screening rules."
                )

        except Exception as e:

            st.error(f"Could not read this CSV: {e}")


# ---------- About Project ----------
elif page == "About Project":

    st.subheader("Project information")

    st.markdown("""
**Project title:** Credit Card Fraud Risk Monitor

**Purpose:** Demonstrate how transaction warning signals
can be screened and how a Large Language Model (LLM)
can explain the result in clear language.

**Technologies**
- Python — application logic
- Streamlit — browser-based website interface
- Pandas — CSV file processing
- Google Gemini API — LLM-generated explanations
- Rule-based risk scoring — transparent demonstration score

**Important distinction:** The scoring rules are not a
trained machine-learning model. The LLM interprets the
supplied transaction details and explains the screening
result. This is an educational prototype, not a real
bank fraud-detection service.
""")

    st.markdown("### Example CSV columns")

    st.code(
        "transaction_id,amount,country_match,known_device,"
        "rapid_attempts,unusual_time\n"
        "TXN-101,1200,True,True,False,False",
        language="csv"
    )

    st.warning(
        "Never upload real card numbers, CVVs, PINs, "
        "passwords, or private customer information."
    )
