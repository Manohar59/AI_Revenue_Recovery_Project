
import sqlite3
import hashlib
import secrets
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(__file__).resolve().parent
DB = BASE / "data" / "revenue.db"

st.set_page_config(
    page_title="AI Revenue Recovery",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DATABASE / AUTHENTICATION
# ============================================================

def conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB)


def init_users():
    c = conn()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    c.commit()
    c.close()


def make_hash(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        120000,
    ).hex()
    return f"{salt}${digest}"


def check_hash(password, stored):
    try:
        salt, digest = stored.split("$", 1)
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt.encode(),
            120000,
        ).hex()
        return secrets.compare_digest(actual, digest)
    except Exception:
        return False


def register(name, username, email, password):
    c = conn()
    try:
        c.execute(
            """
            INSERT INTO users
            (full_name, username, email, password_hash)
            VALUES (?, ?, ?, ?)
            """,
            (
                name.strip(),
                username.strip().lower(),
                email.strip().lower(),
                make_hash(password),
            ),
        )
        c.commit()
        return True, "Registration successful. Please sign in."
    except sqlite3.IntegrityError:
        return False, "Username or email already exists."
    finally:
        c.close()


def login(username, password):
    c = conn()
    row = c.execute(
        """
        SELECT id, full_name, username, email, password_hash
        FROM users
        WHERE username = ? OR email = ?
        """,
        (
            username.strip().lower(),
            username.strip().lower(),
        ),
    ).fetchone()
    c.close()

    if row and check_hash(password, row[4]):
        return {
            "id": row[0],
            "full_name": row[1],
            "username": row[2],
            "email": row[3],
        }

    return None


init_users()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "login"


# ============================================================
# AUTH PAGE
# ============================================================

AUTH_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0798e8 0%, #0877c7 50%, #064b82 100%);
}
[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 1rem !important;
}
section[data-testid="stSidebar"] {
    display: none;
}
div[data-testid="stHorizontalBlock"] {
    max-width: 1080px;
    margin: 45px auto 20px auto;
    gap: 0 !important;
    align-items: stretch !important;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) {
    min-height: 500px;
    padding: 58px 42px !important;
    border-radius: 22px 0 0 22px;
    overflow: hidden;
    background:
        radial-gradient(circle at 78% 78%, #0796f2 0 72px, transparent 73px),
        radial-gradient(circle at 0% 105%, #0877d0 0 125px, transparent 126px),
        linear-gradient(135deg, #008fe9, #005da8);
    position: relative;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1)::after {
    content: "";
    position: absolute;
    width: 230px;
    height: 570px;
    right: -128px;
    top: -35px;
    background: #ffffff;
    border-radius: 50%;
    transform: rotate(-8deg);
    pointer-events: none;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) h2,
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) h4,
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) p {
    position: relative;
    z-index: 2;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) h2 {
    color: white !important;
    font-size: 34px !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) h4 {
    color: white !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 1.5px;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) p {
    color: white !important;
    font-size: 12px !important;
    line-height: 1.7 !important;
    max-width: 285px;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2) {
    min-height: 500px;
    padding: 42px 55px 28px 55px !important;
    border-radius: 0 22px 22px 0;
    background: white;
    box-shadow: 0 25px 55px rgba(0, 35, 80, .30);
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2) h2 {
    text-align: center;
    color: #202020 !important;
    font-size: 34px !important;
    font-weight: 750 !important;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2)
div[data-testid="stTextInput"] input {
    height: 42px !important;
    background: #f6f6f6 !important;
    border: 1px solid #dedede !important;
    border-radius: 7px !important;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2)
div[data-testid="stFormSubmitButton"] button {
    height: 43px !important;
    background: #07558e !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
}
@media (max-width: 850px) {
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(1) {
        display: none;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:nth-child(2) {
        border-radius: 20px;
        max-width: 520px;
        margin: auto;
    }
}
</style>
"""


def auth_page():
    st.markdown(AUTH_CSS, unsafe_allow_html=True)

    left, right = st.columns([0.46, 0.54], gap=None)

    with left:
        st.markdown("## WELCOME")
        st.markdown("#### AI REVENUE RECOVERY")
        st.markdown(
            """
            Intelligent revenue protection and recovery platform.

            Sign in to analyze at-risk transactions, predict recovery
            probability and prioritize revenue opportunities.
            """
        )

    with right:
        if st.session_state.auth_page == "login":
            st.markdown("## Sign in")
            st.markdown(
                "<p style='text-align:center;color:#999;'>"
                "Access your AI Revenue Recovery dashboard"
                "</p>",
                unsafe_allow_html=True,
            )

            with st.form("login_form"):
                username = st.text_input(
                    "👤 User Name",
                    placeholder="Enter username or email",
                )
                password = st.text_input(
                    "🔒 Password",
                    type="password",
                    placeholder="Enter password",
                )
                st.checkbox("Remember me", value=True)

                submitted = st.form_submit_button(
                    "Sign in",
                    use_container_width=True,
                )

                if submitted:
                    if not username or not password:
                        st.error("Please enter username and password.")
                    else:
                        user = login(username, password)
                        if user:
                            st.session_state.logged_in = True
                            st.session_state.user = user
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            st.markdown(
                "<div style='text-align:center;color:#999;margin:8px 0;'>"
                "────────── Or ──────────"
                "</div>",
                unsafe_allow_html=True,
            )

            if st.button("Sign in with other", use_container_width=True):
                st.info("Social login is not connected in this demo.")

            st.markdown(
                "<p style='text-align:center;color:#777;font-size:12px;'>"
                "Don't have an account?"
                "</p>",
                unsafe_allow_html=True,
            )

            if st.button("Sign Up", use_container_width=True):
                st.session_state.auth_page = "register"
                st.rerun()

        else:
            st.markdown("## Create Account")
            st.markdown(
                "<p style='text-align:center;color:#999;'>"
                "Register for your AI Revenue Recovery dashboard"
                "</p>",
                unsafe_allow_html=True,
            )

            with st.form("register_form"):
                name = st.text_input(
                    "👤 Full Name",
                    placeholder="Enter your full name",
                )
                username = st.text_input(
                    "Username",
                    placeholder="Choose a username",
                )
                email = st.text_input(
                    "📧 Email",
                    placeholder="Enter your email",
                )
                password = st.text_input(
                    "🔒 Password",
                    type="password",
                    placeholder="Minimum 6 characters",
                )
                confirm = st.text_input(
                    "🔒 Confirm Password",
                    type="password",
                    placeholder="Confirm your password",
                )

                submitted = st.form_submit_button(
                    "Register",
                    use_container_width=True,
                )

                if submitted:
                    if not all([
                        name.strip(),
                        username.strip(),
                        email.strip(),
                        password,
                        confirm,
                    ]):
                        st.error("Please complete all fields.")
                    elif "@" not in email:
                        st.error("Enter a valid email address.")
                    elif len(password) < 6:
                        st.error("Password must contain at least 6 characters.")
                    elif password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        success, message = register(
                            name, username, email, password
                        )
                        if success:
                            st.success(message)
                            st.session_state.auth_page = "login"
                        else:
                            st.error(message)

            st.markdown(
                "<p style='text-align:center;color:#777;font-size:12px;'>"
                "Already have an account?"
                "</p>",
                unsafe_allow_html=True,
            )

            if st.button("Back to Sign in", use_container_width=True):
                st.session_state.auth_page = "login"
                st.rerun()


if not st.session_state.logged_in:
    auth_page()
    st.stop()


# ============================================================
# DASHBOARD CSS
# ============================================================

st.markdown(
    """
<style>
:root {
    --navy: #062a55;
    --navy-2: #0b3b73;
    --blue: #146bd1;
    --blue-2: #2b7de9;
    --green: #1f9d55;
    --orange: #f28c28;
    --red: #e5484d;
    --purple: #7357d9;
    --border: #e5eaf2;
    --muted: #667085;
}

[data-testid="stAppViewContainer"] {
    background: #f7f9fc;
}

[data-testid="stHeader"] {
    background: #ffffff;
    border-bottom: 1px solid #edf0f5;
}

.block-container {
    max-width: 1500px !important;
    padding-top: 1.35rem !important;
    padding-bottom: 1.2rem !important;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #062b57 0%, #031f43 100%);
}

[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #062b57 0%, #031f43 100%);
    padding-top: 1rem;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.16) !important;
}

[data-testid="stSidebar"] .stRadio > div {
    gap: 5px;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 9px 10px !important;
    border-radius: 8px;
    font-size: 13px !important;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,.10);
}

[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: #0b3b73 !important;
    border: 1px solid rgba(255,255,255,.15) !important;
    color: white !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,.25) !important;
}

.app-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    color: white;
    font-size: 21px;
    font-weight: 800;
    line-height: 1.05;
    padding: 4px 4px 14px 4px;
}

.app-brand-icon {
    font-size: 27px;
}

.app-user {
    color: #b8c7db !important;
    font-size: 12px;
    padding: 0 4px 8px 4px;
}

.main-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 18px;
}

.main-title {
    color: #102a56;
    font-size: 31px;
    font-weight: 800;
    line-height: 1.2;
    margin: 0;
    letter-spacing: -.5px;
}

.main-subtitle {
    color: #64748b;
    font-size: 13px;
    margin-top: 5px;
}

.section-title {
    color: #102a56;
    font-size: 18px;
    font-weight: 750;
    margin: 5px 0 10px 0;
}

.kpi-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 13px 14px;
    min-height: 102px;
    box-shadow: 0 2px 8px rgba(15, 35, 70, .04);
}

.kpi-label {
    color: #344054;
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 5px;
}

.kpi-value {
    color: #102a56;
    font-size: 22px;
    font-weight: 800;
    white-space: nowrap;
}

.kpi-sub {
    color: #667085;
    font-size: 10px;
    margin-top: 4px;
}

.kpi-green { color: #17854b !important; }
.kpi-red { color: #d33a3f !important; }
.kpi-blue { color: #146bd1 !important; }
.kpi-purple { color: #7357d9 !important; }

.chart-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 9px 10px 4px 10px;
    box-shadow: 0 2px 8px rgba(15, 35, 70, .035);
}

.chart-title {
    color: #102a56;
    font-size: 14px;
    font-weight: 750;
    margin: 2px 3px 0 3px;
}

.panel-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 14px;
    box-shadow: 0 2px 8px rgba(15, 35, 70, .035);
}

.insight-line {
    display: flex;
    gap: 9px;
    padding: 8px 0;
    border-bottom: 1px solid #eef2f6;
    color: #344054;
    font-size: 11px;
    line-height: 1.45;
}

.insight-line:last-child {
    border-bottom: 0;
}

.insight-icon {
    width: 22px;
    font-size: 15px;
}

.footer {
    color: #98a2b3;
    font-size: 10px;
    text-align: center;
    margin-top: 15px;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

@media (max-width: 1000px) {
    .main-title {
        font-size: 25px;
    }
    .kpi-value {
        font-size: 18px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# DATA / MODEL
# ============================================================

FEATURES = [
    "amount",
    "days_overdue",
    "customer_tenure_months",
    "previous_failed_payments",
    "customer_segment",
    "payment_method",
    "product_category",
    "region",
]

NUMERIC_FEATURES = [
    "amount",
    "days_overdue",
    "customer_tenure_months",
    "previous_failed_payments",
]

CATEGORICAL_FEATURES = [
    "customer_segment",
    "payment_method",
    "product_category",
    "region",
]


def create_demo_transactions():
    """Create the demo transactions table if it is missing or invalid."""
    rng = np.random.default_rng(42)
    n = 2500

    customer_segments = ["SMB", "Mid-Market", "Enterprise"]
    payment_methods = ["UPI", "Credit Card", "Debit Card", "Net Banking"]
    product_categories = ["Software", "Consulting", "Subscription", "Hardware"]
    regions = ["North", "South", "East", "West"]

    demo = pd.DataFrame({
        "transaction_id": [f"TXN{i:05d}" for i in range(1, n + 1)],
        "customer_id": [f"CUST{rng.integers(1, 700):04d}" for _ in range(n)],
        "amount": np.round(rng.lognormal(mean=7.3, sigma=0.75, size=n), 2),
        "days_overdue": rng.integers(1, 61, n),
        "customer_tenure_months": rng.integers(1, 73, n),
        "previous_failed_payments": rng.integers(0, 6, n),
        "customer_segment": rng.choice(customer_segments, n, p=[0.50, 0.35, 0.15]),
        "payment_method": rng.choice(payment_methods, n),
        "product_category": rng.choice(product_categories, n),
        "region": rng.choice(regions, n),
    })

    segment_bonus = demo["customer_segment"].map({
        "SMB": 0.00, "Mid-Market": 0.12, "Enterprise": 0.20
    })
    payment_bonus = demo["payment_method"].map({
        "UPI": 0.15, "Credit Card": 0.12, "Debit Card": 0.02, "Net Banking": 0.05
    })

    score = (
        1.1
        - 0.045 * demo["days_overdue"]
        - 0.35 * demo["previous_failed_payments"]
        + 0.012 * demo["customer_tenure_months"]
        + segment_bonus
        + payment_bonus
        + rng.normal(0, 0.55, n)
    )

    probability = 1 / (1 + np.exp(-score))
    demo["recovered"] = rng.binomial(1, probability)

    c = conn()
    try:
        demo.to_sql("transactions", c, if_exists="replace", index=False)
        c.commit()
    finally:
        c.close()

    return demo


@st.cache_data
def load_data():
    required_columns = {
        "transaction_id", "customer_id", "amount", "days_overdue",
        "customer_tenure_months", "previous_failed_payments",
        "customer_segment", "payment_method", "product_category",
        "region", "recovered"
    }

    c = conn()
    try:
        table_exists = c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='transactions'"
        ).fetchone() is not None

        if table_exists:
            columns = {row[1] for row in c.execute("PRAGMA table_info(transactions)").fetchall()}
        else:
            columns = set()

        if not required_columns.issubset(columns):
            c.close()
            return create_demo_transactions()

        df = pd.read_sql_query("SELECT * FROM transactions", c)

        if df.empty:
            c.close()
            return create_demo_transactions()

        return df
    finally:
        try:
            c.close()
        except Exception:
            pass


def build_pipeline():
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return Pipeline(
        [
            ("prep", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )


@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df["recovered"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "auc": roc_auc_score(y_test, probabilities),
        "y_test": y_test,
        "predictions": predictions,
        "probabilities": probabilities,
    }

    return model, metrics


df = load_data()

if df.empty:
    st.error(
        "The transactions table is empty. Run "
        "`python generate_data.py` first."
    )
    st.stop()

model, model_metrics = train_model(df)


# ============================================================
# BUSINESS LOGIC
# ============================================================

def priority(probability, amount):
    expected = probability * amount

    if expected >= 500 or probability >= 0.75:
        return "High", expected

    if expected >= 200 or probability >= 0.45:
        return "Medium", expected

    return "Low", expected


def recovery_score(probability):
    return int(round(probability * 100))


def action(row, probability):
    if probability >= 0.75:
        if row["days_overdue"] <= 7:
            return (
                "Send payment reminder with one-click payment link."
            )
        return (
            "Contact customer directly and offer a short payment plan."
        )

    if probability >= 0.45:
        return (
            "Send personalized reminder and limited-time payment incentive."
        )

    return (
        "Use low-cost automated follow-up and avoid expensive manual outreach."
    )


def score_class(level):
    if level == "High":
        return "score-high"
    if level == "Medium":
        return "score-medium"
    return "score-low"


def enrich_failed(data):
    result = data[data["recovered"] == 0].copy()

    if result.empty:
        return result

    result["recovery_probability"] = model.predict_proba(
        result[FEATURES]
    )[:, 1]

    result["recovery_score"] = (
        result["recovery_probability"] * 100
    ).round().astype(int)

    values = result.apply(
        lambda row: priority(
            row["recovery_probability"],
            row["amount"],
        ),
        axis=1,
    )

    result["priority"] = [v[0] for v in values]
    result["expected_recovery"] = [v[1] for v in values]

    result["recommended_action"] = result.apply(
        lambda row: action(
            row,
            row["recovery_probability"],
        ),
        axis=1,
    )

    return result


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="app-brand">
            <span class="app-brand-icon">💰</span>
            <span>AI Revenue<br>Recovery</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='app-user'>Welcome, {st.session_state.user['full_name']}</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "📊 Executive Dashboard",
            "🎯 Recovery Opportunities",
            "👥 Customer Risk Analysis",
            "🤖 AI Prediction",
            "📤 Upload & Predict",
            "🧠 Model Insights",
            "💡 AI Business Insights",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### 🔎 Filters")

    selected_segment = st.selectbox(
        "Customer Segment",
        ["All"] + sorted(df["customer_segment"].unique().tolist()),
    )

    selected_region = st.selectbox(
        "Region",
        ["All"] + sorted(df["region"].unique().tolist()),
    )

    st.divider()

    if st.button("🚪 Sign out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.user = None
        st.rerun()

# ============================================================
# FILTER DATA
# ============================================================

filtered = df.copy()

if selected_segment != "All":
    filtered = filtered[
        filtered["customer_segment"] == selected_segment
    ]

if selected_region != "All":
    filtered = filtered[
        filtered["region"] == selected_region
    ]

failed = enrich_failed(filtered)


# ============================================================
# EXECUTIVE DASHBOARD
# ============================================================

if page == "📊 Executive Dashboard":

    st.markdown(
        """
        <div class="main-header">
            <div>
                <div class="main-title">📈 AI Revenue Recovery</div>
                <div class="main-subtitle">
                    Intelligent revenue protection, recovery prioritization
                    and AI-driven action recommendations.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_value = filtered["amount"].sum()
    recovered_value = filtered.loc[
        filtered["recovered"] == 1, "amount"
    ].sum()
    risk_value = filtered.loc[
        filtered["recovered"] == 0, "amount"
    ].sum()
    expected_value = (
        failed["expected_recovery"].sum()
        if not failed.empty else 0
    )
    recovery_rate = (
        recovered_value / total_value * 100
        if total_value else 0
    )
    at_risk_customers = (
        failed["customer_id"].nunique()
        if not failed.empty else 0
    )
    high_priority = (
        int((failed["priority"] == "High").sum())
        if not failed.empty else 0
    )

    # KPI row
    kpi_data = [
        (
            "💼", "Total Transaction Value",
            f"₹{total_value:,.0f}",
            "All Transactions", ""
        ),
        (
            "🟢", "Recovered Revenue",
            f"₹{recovered_value:,.0f}",
            f"↑ {recovery_rate:.1f}% Recovery Rate",
            "kpi-green"
        ),
        (
            "🚨", "Revenue at Risk",
            f"₹{risk_value:,.0f}",
            f"↓ {max(0, 100-recovery_rate):.1f}% At Risk",
            "kpi-red"
        ),
        (
            "🤖", "AI Expected Recovery",
            f"₹{expected_value:,.0f}",
            "Expected Additional Recovery", "kpi-blue"
        ),
        (
            "👥", "At Risk Customers",
            f"{at_risk_customers:,}",
            "Unique Customers", ""
        ),
        (
            "🎯", "High Priority",
            f"{high_priority:,}",
            "High Priority Cases", "kpi-purple"
        ),
    ]

    cols = st.columns(6, gap="small")

    for col, (icon, label, value, sub, cls) in zip(cols, kpi_data):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{icon}&nbsp; {label}</div>
                    <div class="kpi-value {cls}">{value}</div>
                    <div class="kpi-sub {cls}">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # Chart row
    # --------------------------------------------------------

    chart1, chart2, chart3, chart4 = st.columns(
        [1.15, 1.05, 1.15, 1.05],
        gap="small",
    )

    # Recovery overview
    with chart1:
        st.markdown(
            '<div class="chart-card"><div class="chart-title">'
            'Recovery Overview'
            '</div>',
            unsafe_allow_html=True,
        )

        overview = pd.DataFrame({
            "Metric": ["At Risk", "Recovered", "AI Expected"],
            "Value": [
                risk_value,
                recovered_value,
                expected_value,
            ],
        })

        fig = go.Figure(
            go.Bar(
                x=overview["Metric"],
                y=overview["Value"],
                text=[
                    f"₹{v:,.0f}"
                    for v in overview["Value"]
                ],
                textposition="outside",
                marker_color=[
                    "#146bd1",
                    "#1f9d55",
                    "#b7cdf4",
                ],
            )
        )
        fig.update_layout(
            height=220,
            margin=dict(l=8, r=8, t=18, b=8),
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            yaxis=dict(
                gridcolor="#e9eef5",
                zeroline=False,
            ),
            xaxis=dict(
                title=None,
                tickfont=dict(size=9),
            ),
            font=dict(color="#344054", size=10),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Segment donut
    with chart2:
        st.markdown(
            '<div class="chart-card"><div class="chart-title">'
            'Recovery by Segment'
            '</div>',
            unsafe_allow_html=True,
        )

        segment = (
            filtered.groupby("customer_segment")["amount"]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            segment,
            names="customer_segment",
            values="amount",
            hole=0.58,
        )
        fig.update_traces(
            textinfo="percent",
            textfont_size=10,
        )
        fig.update_layout(
            height=220,
            margin=dict(l=4, r=4, t=10, b=4),
            paper_bgcolor="white",
            legend=dict(
                orientation="v",
                x=1.02,
                y=.5,
                font=dict(size=8),
            ),
            font=dict(color="#344054"),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Recovery rate by segment
    with chart3:
        st.markdown(
            '<div class="chart-card"><div class="chart-title">'
            'Recovery Rate by Segment'
            '</div>',
            unsafe_allow_html=True,
        )

        seg_rate = (
            filtered.groupby("customer_segment")["recovered"]
            .mean()
            .mul(100)
            .reset_index(name="Recovery Rate")
        )

        fig = px.bar(
            seg_rate,
            x="customer_segment",
            y="Recovery Rate",
            text="Recovery Rate",
        )
        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            marker_color="#146bd1",
        )
        fig.update_layout(
            height=220,
            margin=dict(l=8, r=8, t=18, b=8),
            yaxis=dict(
                range=[0, max(100, seg_rate["Recovery Rate"].max() + 12)],
                gridcolor="#e9eef5",
                ticksuffix="%",
            ),
            xaxis=dict(tickfont=dict(size=8)),
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(color="#344054", size=9),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Risk donut
    with chart4:
        st.markdown(
            '<div class="chart-card"><div class="chart-title">'
            'Risk Level Distribution'
            '</div>',
            unsafe_allow_html=True,
        )

        if not failed.empty:
            risk_counts = (
                failed["priority"]
                .value_counts()
                .reindex(["High", "Medium", "Low"])
                .fillna(0)
                .reset_index()
            )
            risk_counts.columns = ["Risk", "Count"]

            fig = px.pie(
                risk_counts,
                names="Risk",
                values="Count",
                hole=0.58,
                color="Risk",
                color_discrete_map={
                    "High": "#e5484d",
                    "Medium": "#f28c28",
                    "Low": "#1f9d55",
                },
            )
            fig.update_traces(
                textinfo="percent",
                textfont_size=10,
            )
            fig.update_layout(
                height=220,
                margin=dict(l=4, r=4, t=10, b=4),
                paper_bgcolor="white",
                legend=dict(
                    orientation="v",
                    x=1.0,
                    y=.5,
                    font=dict(size=8),
                ),
                font=dict(color="#344054"),
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
            )
        else:
            st.info("No at-risk transactions.")
        st.markdown("</div>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # Recovery table + insights + payment chart
    # --------------------------------------------------------

    left, middle, right = st.columns(
        [1.55, 0.95, 0.95],
        gap="small",
    )

    with left:
        st.markdown(
            '<div class="panel-card"><div class="chart-title">'
            '🔥 Top Recovery Opportunities'
            '</div>',
            unsafe_allow_html=True,
        )

        if not failed.empty:

            top = (
                failed
                .sort_values(
                    "expected_recovery",
                    ascending=False,
                )
                .head(7)
                .copy()
            )

            table = pd.DataFrame({
                "Rank": range(1, len(top) + 1),
                "Transaction ID": top["transaction_id"],
                "Customer": top["customer_id"],
                "Amount": top["amount"].map(
                    lambda x: f"₹{x:,.0f}"
                ),
                "Days": top["days_overdue"],
                "Recovery": (
                    top["recovery_probability"] * 100
                ).round(0).astype(int).astype(str) + "%",
                "Score": (
                    top["recovery_score"]
                    .astype(str) + "/100"
                ),
                "Priority": top["priority"],
                "Expected": top["expected_recovery"].map(
                    lambda x: f"₹{x:,.0f}"
                ),
            })

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
                height=275,
            )

        else:
            st.info("No recovery opportunities.")

        st.markdown("</div>", unsafe_allow_html=True)

    with middle:
        st.markdown(
            '<div class="panel-card"><div class="chart-title">'
            '💡 AI Insights'
            '</div>',
            unsafe_allow_html=True,
        )

        insights = []

        seg = (
            filtered.groupby("customer_segment")["recovered"]
            .mean()
            .sort_values(ascending=False)
        )
        if not seg.empty:
            insights.append(
                f"🏆 {seg.index[0]} has the highest recovery rate "
                f"({seg.iloc[0]*100:.1f}%)."
            )

        if not failed.empty:
            high_share = (
                failed["priority"].eq("High").mean() * 100
            )
            insights.append(
                f"🎯 {high_share:.1f}% of at-risk cases are high priority."
            )

            overdue_30 = failed[failed["days_overdue"] > 30]
            if not overdue_30.empty:
                insights.append(
                    f"⏰ {len(overdue_30):,} cases are overdue by more than 30 days."
                )

        insights.append(
            f"💰 AI identifies ₹{expected_value:,.0f} "
            f"as expected recoverable revenue."
        )

        for insight in insights[:5]:
            st.markdown(
                f'<div class="insight-line">{insight}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            '<div class="panel-card"><div class="chart-title">'
            '💳 Recovery by Payment Method'
            '</div>',
            unsafe_allow_html=True,
        )

        payment_rate = (
            filtered.groupby("payment_method")["recovered"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Recovery Rate")
        )

        fig = px.bar(
            payment_rate,
            x="Recovery Rate",
            y="payment_method",
            orientation="h",
            text="Recovery Rate",
        )
        fig.update_traces(
            texttemplate="%{text:.0f}%",
            textposition="outside",
            marker_color="#146bd1",
        )
        fig.update_layout(
            height=275,
            margin=dict(l=4, r=28, t=5, b=5),
            xaxis=dict(
                range=[0, 110],
                ticksuffix="%",
                gridcolor="#eef2f6",
            ),
            yaxis=dict(
                title=None,
                tickfont=dict(size=8),
            ),
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(color="#344054", size=9),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # Model performance + upload panel
    # --------------------------------------------------------

    model_col, upload_col = st.columns(
        [3.1, 0.9],
        gap="small",
    )

    with model_col:
        st.markdown(
            '<div class="panel-card"><div class="chart-title">'
            '🧠 Model Performance'
            '</div>',
            unsafe_allow_html=True,
        )

        a, b, c, d, e = st.columns(5)

        a.metric("Accuracy", f"{model_metrics['accuracy']:.1%}")
        b.metric("Precision", f"{model_metrics['precision']:.1%}")
        c.metric("Recall", f"{model_metrics['recall']:.1%}")
        d.metric("F1 Score", f"{model_metrics['f1']:.1%}")
        e.metric("ROC-AUC", f"{model_metrics['auc']:.2f}")

        st.markdown("</div>", unsafe_allow_html=True)

    with upload_col:
        st.markdown(
            """
            <div class="panel-card">
                <div class="chart-title">📤 Upload New Data & Predict</div>
                <p style="font-size:11px;color:#667085;line-height:1.5;">
                    Upload transaction CSV data to get AI recovery
                    predictions instantly.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.info(
            "Use 'Upload & Predict' in the sidebar for batch analysis."
        )

    st.markdown(
        "<div class='footer'>© 2026 AI Revenue Recovery System "
        "| Intelligent. Predictive. Recover More.</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# RECOVERY OPPORTUNITIES
# ============================================================

elif page == "🎯 Recovery Opportunities":

    st.markdown(
        "### 🎯 AI-Prioritized Recovery Queue"
    )

    if failed.empty:
        st.success("No recovery opportunities found.")
    else:

        p1, p2 = st.columns(2)

        with p1:
            min_probability = st.slider(
                "Minimum Recovery Probability",
                0,
                100,
                0,
                5,
            ) / 100

        with p2:
            priority_filter = st.multiselect(
                "Priority",
                ["High", "Medium", "Low"],
                default=[
                    "High",
                    "Medium",
                    "Low",
                ],
            )

        queue = failed[
            (
                failed["recovery_probability"]
                >= min_probability
            )
            &
            (
                failed["priority"].isin(
                    priority_filter
                )
            )
        ].sort_values(
            "expected_recovery",
            ascending=False,
        ).copy()

        display = pd.DataFrame(
            {
                "Transaction": queue["transaction_id"],
                "Customer": queue["customer_id"],
                "Amount": queue["amount"].map(
                    lambda x: f"₹{x:,.0f}"
                ),
                "Days Overdue": queue["days_overdue"],
                "Segment": queue["customer_segment"],
                "Payment Method": queue["payment_method"],
                "Recovery Probability": (
                    queue["recovery_probability"] * 100
                ).round(1).astype(str) + "%",
                "Recovery Score": (
                    queue["recovery_score"].astype(str)
                    + "/100"
                ),
                "Priority": queue["priority"],
                "Expected Recovery": queue[
                    "expected_recovery"
                ].map(
                    lambda x: f"₹{x:,.0f}"
                ),
                "AI Recommended Action": queue[
                    "recommended_action"
                ],
            }
        )

        st.write(
            f"**{len(queue):,} opportunities found**"
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇️ Download Recovery Report",
            display.to_csv(index=False).encode("utf-8"),
            "AI_Recovery_Report.csv",
            "text/csv",
        )


# ============================================================
# CUSTOMER RISK ANALYSIS
# ============================================================

elif page == "👥 Customer Risk Analysis":

    st.markdown("### 👥 Customer Risk Analysis")

    if failed.empty:
        st.success("No at-risk customers in the current filters.")
    else:

        customer_summary = (
            failed.groupby("customer_id")
            .agg(
                Transactions=("transaction_id", "count"),
                Total_Amount=("amount", "sum"),
                Max_Days_Overdue=("days_overdue", "max"),
                Avg_Recovery_Probability=(
                    "recovery_probability",
                    "mean",
                ),
                Expected_Recovery=(
                    "expected_recovery",
                    "sum",
                ),
            )
            .reset_index()
        )

        customer_summary["Risk Score"] = (
            100
            - customer_summary[
                "Avg_Recovery_Probability"
            ] * 100
        ).round().astype(int)

        customer_summary["Risk Level"] = pd.cut(
            customer_summary["Risk Score"],
            bins=[-1, 30, 60, 100],
            labels=["Low", "Medium", "High"],
        )

        customer_summary = customer_summary.sort_values(
            "Expected_Recovery",
            ascending=False,
        )

        a, b, c = st.columns(3)

        a.metric(
            "Customers at Risk",
            f"{len(customer_summary):,}",
        )

        b.metric(
            "High Risk Customers",
            f"{int((customer_summary['Risk Level'] == 'High').sum()):,}",
        )

        c.metric(
            "Expected Recovery",
            f"₹{customer_summary['Expected_Recovery'].sum():,.0f}",
        )

        display = customer_summary.copy()

        display["Total Amount"] = display[
            "Total_Amount"
        ].map(
            lambda x: f"₹{x:,.0f}"
        )

        display["Recovery Probability"] = (
            display[
                "Avg_Recovery_Probability"
            ] * 100
        ).round(1).astype(str) + "%"

        display["Expected Recovery"] = display[
            "Expected_Recovery"
        ].map(
            lambda x: f"₹{x:,.0f}"
        )

        display = display[
            [
                "customer_id",
                "Transactions",
                "Total Amount",
                "Max_Days_Overdue",
                "Recovery Probability",
                "Risk Score",
                "Risk Level",
                "Expected Recovery",
            ]
        ]

        display.columns = [
            "Customer",
            "Transactions",
            "Total Amount",
            "Max Days Overdue",
            "Recovery Probability",
            "Risk Score",
            "Risk Level",
            "Expected Recovery",
        ]

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# AI PREDICTION
# ============================================================

elif page == "🤖 AI Prediction":

    st.markdown("### 🤖 AI Recovery Prediction")

    with st.form("prediction_form"):

        a, b, c = st.columns(3)

        amount = a.number_input(
            "Transaction Amount (₹)",
            min_value=100.0,
            max_value=1000000.0,
            value=1500.0,
            step=100.0,
        )

        overdue = b.number_input(
            "Days Overdue",
            min_value=0,
            max_value=365,
            value=10,
            step=1,
        )

        tenure = c.number_input(
            "Customer Tenure (Months)",
            min_value=1,
            max_value=120,
            value=18,
            step=1,
        )

        a, b, c = st.columns(3)

        previous = a.number_input(
            "Previous Failed Payments",
            min_value=0,
            max_value=20,
            value=1,
            step=1,
        )

        segment = b.selectbox(
            "Customer Segment",
            sorted(
                df["customer_segment"].unique()
            ),
        )

        payment = c.selectbox(
            "Payment Method",
            sorted(
                df["payment_method"].unique()
            ),
        )

        a, b = st.columns(2)

        category = a.selectbox(
            "Product Category",
            sorted(
                df["product_category"].unique()
            ),
        )

        region = b.selectbox(
            "Region",
            sorted(
                df["region"].unique()
            ),
        )

        submit = st.form_submit_button(
            "🚀 Predict Recovery",
            use_container_width=True,
        )

    if submit:

        input_data = pd.DataFrame(
            [
                {
                    "amount": amount,
                    "days_overdue": overdue,
                    "customer_tenure_months": tenure,
                    "previous_failed_payments": previous,
                    "customer_segment": segment,
                    "payment_method": payment,
                    "product_category": category,
                    "region": region,
                }
            ]
        )

        probability = float(
            model.predict_proba(
                input_data
            )[0, 1]
        )

        level, expected = priority(
            probability,
            amount,
        )

        score = recovery_score(
            probability
        )

        a, b, c = st.columns(3)

        a.metric(
            "Recovery Probability",
            f"{probability:.1%}",
        )

        b.metric(
            "AI Recovery Score",
            f"{score}/100",
        )

        c.metric(
            "Expected Recovery",
            f"₹{expected:,.0f}",
        )

        st.markdown(
            "### 🎯 Recovery Priority"
        )

        st.success(
            f"{level} priority"
        )

        st.markdown(
            "### 💡 AI Recommended Action"
        )

        st.info(
            action(
                input_data.iloc[0],
                probability,
            )
        )


# ============================================================
# CSV UPLOAD & PREDICTION
# ============================================================

elif page == "📤 Upload & Predict":

    st.markdown(
        "### 📤 Upload Transaction Data & Predict"
    )

    st.write(
        "Upload a CSV containing the same transaction features "
        "used by the AI model."
    )

    st.code(
        ", ".join(FEATURES),
        language="text",
    )

    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"],
    )

    if uploaded:

        try:

            uploaded_df = pd.read_csv(
                uploaded
            )

            missing = [
                col
                for col in FEATURES
                if col not in uploaded_df.columns
            ]

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            else:

                prediction_df = uploaded_df[
                    FEATURES
                ].copy()

                probabilities = (
                    model.predict_proba(
                        prediction_df
                    )[:, 1]
                )

                uploaded_df[
                    "Recovery Probability"
                ] = (
                    probabilities * 100
                ).round(1)

                uploaded_df[
                    "Recovery Score"
                ] = (
                    probabilities * 100
                ).round().astype(int)

                priorities = []
                expected_recoveries = []
                actions = []

                for index, row in uploaded_df.iterrows():

                    p = probabilities[index]

                    level, expected = priority(
                        p,
                        row["amount"],
                    )

                    priorities.append(
                        level
                    )

                    expected_recoveries.append(
                        expected
                    )

                    actions.append(
                        action(
                            row,
                            p,
                        )
                    )

                uploaded_df[
                    "Priority"
                ] = priorities

                uploaded_df[
                    "Expected Recovery"
                ] = expected_recoveries

                uploaded_df[
                    "AI Recommended Action"
                ] = actions

                st.success(
                    f"Successfully analyzed "
                    f"{len(uploaded_df):,} transactions."
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Transactions Analyzed",
                    f"{len(uploaded_df):,}",
                )

                b.metric(
                    "Expected Recovery",
                    f"₹{uploaded_df['Expected Recovery'].sum():,.0f}",
                )

                c.metric(
                    "High Priority",
                    f"{int((uploaded_df['Priority'] == 'High').sum()):,}",
                )

                st.dataframe(
                    uploaded_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "⬇️ Download AI Recovery Results",
                    uploaded_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    "AI_Recovery_Predictions.csv",
                    "text/csv",
                )

        except Exception as error:

            st.error(
                f"Could not process the CSV: {error}"
            )


# ============================================================
# MODEL INSIGHTS
# ============================================================

elif page == "🧠 Model Insights":

    st.markdown(
        "### 🧠 Model Performance"
    )

    a, b, c, d, e = st.columns(5)

    a.metric(
        "Accuracy",
        f"{model_metrics['accuracy']:.1%}",
    )

    b.metric(
        "Precision",
        f"{model_metrics['precision']:.1%}",
    )

    c.metric(
        "Recall",
        f"{model_metrics['recall']:.1%}",
    )

    d.metric(
        "F1 Score",
        f"{model_metrics['f1']:.1%}",
    )

    e.metric(
        "ROC-AUC",
        f"{model_metrics['auc']:.3f}",
    )

    st.markdown("### 📉 ROC Curve")

    fpr, tpr, _ = roc_curve(
        model_metrics["y_test"],
        model_metrics["probabilities"],
    )

    roc_df = pd.DataFrame(
        {
            "False Positive Rate": fpr,
            "True Positive Rate": tpr,
        }
    )

    st.line_chart(
        roc_df.set_index(
            "False Positive Rate"
        )
    )

    st.markdown("### 🔢 Confusion Matrix")

    cm = confusion_matrix(
        model_metrics["y_test"],
        model_metrics["predictions"],
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Not Recovered", "Actual Recovered"],
        columns=["Predicted Not Recovered", "Predicted Recovered"],
    )

    st.dataframe(
        cm_df,
        use_container_width=False,
    )

    st.markdown("### 🔬 Model Methodology")

    st.markdown(
        """
        **1. Transaction profiling**

        The model uses transaction amount, overdue days,
        customer tenure, previous failed payments, customer
        segment, payment method, product category and region.

        **2. Machine learning**

        Logistic Regression predicts the probability that an
        at-risk transaction can be recovered.

        **3. Recovery Score**

        `Recovery Score = Recovery Probability × 100`

        **4. Expected Recovery**

        `Expected Recovery = Recovery Probability × Transaction Amount`

        **5. Business prioritization**

        The system converts the prediction into High, Medium
        or Low recovery priority and recommends an action.
        """
    )


# ============================================================
# AI BUSINESS INSIGHTS
# ============================================================

elif page == "💡 AI Business Insights":

    st.markdown(
        "### 💡 AI-Generated Business Insights"
    )

    if filtered.empty:

        st.info("No data available for the selected filters.")

    else:

        insights = []

        segment_stats = (
            filtered.groupby("customer_segment")
            .agg(
                Amount=("amount", "sum"),
                Recovery_Rate=("recovered", "mean"),
            )
            .sort_values(
                "Recovery_Rate",
                ascending=False,
            )
        )

        if not segment_stats.empty:

            best_segment = segment_stats.index[0]
            best_rate = (
                segment_stats.iloc[0]["Recovery_Rate"]
                * 100
            )

            insights.append(
                f"**{best_segment}** currently has the highest "
                f"recovery rate at **{best_rate:.1f}%**."
            )

        overdue_30 = filtered[
            filtered["days_overdue"] > 30
        ]

        overdue_under_30 = filtered[
            filtered["days_overdue"] <= 30
        ]

        if (
            not overdue_30.empty
            and not overdue_under_30.empty
        ):

            rate_30 = overdue_30["recovered"].mean() * 100
            rate_under = (
                overdue_under_30["recovered"].mean()
                * 100
            )

            difference = rate_under - rate_30

            if difference > 0:

                insights.append(
                    f"Transactions overdue by more than 30 days "
                    f"have a **{difference:.1f} percentage-point lower "
                    f"recovery rate** than transactions overdue 30 days "
                    f"or less."
                )

        if not failed.empty:

            high_share = (
                failed["priority"]
                .eq("High")
                .mean()
                * 100
            )

            insights.append(
                f"**{high_share:.1f}%** of at-risk transactions "
                f"are classified as high priority by the AI recovery model."
            )

            top_method = (
                failed.groupby("payment_method")[
                    "recovery_probability"
                ]
                .mean()
                .sort_values(
                    ascending=False
                )
            )

            if not top_method.empty:

                insights.append(
                    f"**{top_method.index[0]}** has the highest "
                    f"average predicted recovery probability among "
                    f"the payment methods in the current data."
                )

        for i, insight in enumerate(insights, 1):

            st.markdown(
                f"""
                <div class="insight-card">
                    <b>Insight {i}</b><br>
                    {insight}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            "### 💳 Recovery Probability by Payment Method"
        )

        payment_stats = (
            failed.groupby("payment_method")[
                "recovery_probability"
            ]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )

        st.bar_chart(
            payment_stats
        )

        st.markdown(
            "### 👥 Recovery Rate by Customer Segment"
        )

        segment_chart = (
            filtered.groupby("customer_segment")[
                "recovered"
            ]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )

        st.bar_chart(
            segment_chart
        )


# ============================================================
# ABOUT
# ============================================================

elif page == "ℹ️ About":

    st.markdown(
        "### ℹ️ About AI Revenue Recovery"
    )

    st.markdown(
        """
        ## AI Revenue Recovery System

        **Objective**

        Predict which at-risk transactions are most likely to
        be recovered and prioritize collection efforts based on
        expected financial value.

        ### Technology

        - Python
        - Streamlit
        - Pandas
        - NumPy
        - Scikit-learn
        - SQLite

        ### Machine Learning

        **Logistic Regression**

        The model predicts recovery probability using customer
        and transaction characteristics.

        ### Core Business Formula

        `Expected Recovery = Recovery Probability × Transaction Amount`

        ### Main Features

        - Executive dashboard
        - AI recovery queue
        - Customer risk analysis
        - AI recovery score
        - Individual prediction
        - CSV batch prediction
        - Model evaluation
        - AI business insights
        - User registration and authentication

        ### Important Note

        The supplied demo dataset is synthetic. For production
        use, the model should be retrained on real historical
        transaction data and evaluated using time-based validation.
        """
    )


