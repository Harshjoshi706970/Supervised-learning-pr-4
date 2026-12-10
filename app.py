import re
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import streamlit as st

st.set_page_config(page_title="PR:4 Message Intelligence System", layout="wide")


# Load the artifacts exported from pr4.ipynb
@st.cache_resource
def load_notebook_models():
    return joblib.load("saved_pr4_models.pkl")


data = load_notebook_models()
imputer = data["imputer"]
scaler = data["scaler"]
models = data["models"]
metrics_df = data["metrics_df"]

# Exact 12 feature columns from cell 34 of pr4.ipynb
FEATURE_COLS = [
    "message_length",
    "word_count",
    "num_urls",
    "num_digits",
    "num_special_chars",
    "spam_keyword_score",
    "legit_keyword_score",
    "sender_activity_score",
    "sender_account_age_days",
    "messages_sent_last_24h",
    "hour_of_day",
    "day_of_week",
]

st.title("🛡️ PR:4 Message Intelligence System")
st.markdown(
    "Powered directly by your trained models from **`pr4.ipynb`** (KNN, SVM"
    " Linear, SVM RBF, and Gaussian Naive Bayes)."
)

# Sidebar Model Selector
st.sidebar.header("⚙️ Model Selection")
model_choice = st.sidebar.selectbox("Select Model:", list(models.keys()))
selected_model = models[model_choice]

tab1, tab2, tab3 = st.tabs(
    ["🔍 Live Spam Detector", "📊 Notebook Metrics", "📈 SVM Support Vectors"]
)

# ==========================================
# TAB 1: LIVE PREDICTION
# ==========================================
with tab1:
    col1, col2 = st.columns([1.2, 1])

    with col1:
        msg_text = st.text_area(
            "Enter Message Text:",
            value=(
                "URGENT! You have won a FREE gift card. Click"
                " http://claim-prize.com now!"
            ),
            height=130,
        )

        # Auto-calculate text statistics from input
        message_length = len(msg_text)
        word_count = len(msg_text.split())
        num_urls = len(re.findall(r"http[s]?://|www\.", msg_text))
        num_digits = sum(c.isdigit() for c in msg_text)
        num_special_chars = len(re.findall(r"[^a-zA-Z0-9\s]", msg_text))

        # Auto-calculate keyword scores based on your notebook's CountVectorizer analysis
        spam_keywords = [
            "free",
            "offer",
            "gift",
            "win",
            "winner",
            "claim",
            "urgent",
            "prize",
            "limited",
        ]
        legit_keywords = [
            "invoice",
            "please",
            "report",
            "meeting",
            "timeline",
            "attached",
            "feedback",
            "thanks",
        ]

        text_lower = msg_text.lower()
        detected_spam_score = sum(w in text_lower for w in spam_keywords)
        detected_legit_score = sum(w in text_lower for w in legit_keywords)

        st.info(
            f"**Auto-Extracted Text Stats:** Length: `{message_length}` | Words:"
            f" `{word_count}` | URLs: `{num_urls}` | Digits: `{num_digits}` |"
            f" Special Chars: `{num_special_chars}`"
        )

    with col2:
        st.markdown("**Sender & Time Features**")
        c1, c2 = st.columns(2)
        with c1:
            spam_keyword_score = st.number_input(
                "Spam Keyword Score", min_value=0, value=int(detected_spam_score)
            )
            sender_activity_score = st.number_input(
                "Sender Activity Score", min_value=0.0, value=40.0
            )
            messages_sent_last_24h = st.number_input(
                "Messages Sent (Last 24h)", min_value=0, value=10
            )
            hour_of_day = st.slider("Hour of Day", 0, 23, 14)
        with c2:
            legit_keyword_score = st.number_input(
                "Legit Keyword Score", min_value=0, value=int(detected_legit_score)
            )
            sender_account_age_days = st.number_input(
                "Sender Account Age (Days)", min_value=0, value=30
            )
            day_of_week = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)

    if st.button("🚀 Predict Message", type="primary"):
        # Create DataFrame matching exact notebook column order
        input_df = pd.DataFrame(
            [[
                message_length,
                word_count,
                num_urls,
                num_digits,
                num_special_chars,
                spam_keyword_score,
                legit_keyword_score,
                sender_activity_score,
                sender_account_age_days,
                messages_sent_last_24h,
                hour_of_day,
                day_of_week,
            ]],
            columns=FEATURE_COLS,
        )

        # Scale using the exact StandardScaler (sc) from your notebook
        input_scaled = scaler.transform(input_df)

        # Predict
        pred = selected_model.predict(input_scaled)[0]
        probs = selected_model.predict_proba(input_scaled)[0]

        st.divider()
        if pred == 1:
            st.error(
                f"🚨 **SPAM MESSAGE (1)** — Confidence: **{probs[1]*100:.2f}%**"
                f" | Model: `{model_choice}`"
            )
        else:
            st.success(
                f"✅ **LEGITIMATE MESSAGE (0)** — Confidence:"
                f" **{probs[0]*100:.2f}%** | Model: `{model_choice}`"
            )

# ==========================================
# TAB 2: NOTEBOOK MODEL COMPARISON
# ==========================================
with tab2:
    st.subheader("Evaluation Metrics from Notebook (`com`)")
    st.dataframe(metrics_df, use_container_width=True)

# ==========================================
# TAB 3: SVM PCA VISUALIZATION
# ==========================================
with tab3:
    st.subheader("SVM Margin Separation and Support Vectors")
    X_train = data["X_train"]
    y_train = data["y_train"]

    pca = PCA(n_components=2)
    X_train_2d = pca.fit_transform(X_train)

    svm_plot = SVC(kernel="linear", C=1)
    svm_plot.fit(X_train_2d, y_train)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        X_train_2d[:, 0], X_train_2d[:, 1], c=y_train, cmap="coolwarm", alpha=0.6
    )
    ax.scatter(
        svm_plot.support_vectors_[:, 0],
        svm_plot.support_vectors_[:, 1],
        s=100,
        facecolors="none",
        edgecolors="black",
        label="Support Vectors",
    )
    ax.set_title("SVM Margin Separation and Support Vectors")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend()
    st.pyplot(fig)