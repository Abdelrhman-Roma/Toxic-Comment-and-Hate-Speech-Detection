
import streamlit as st
import requests
import plotly.graph_objects as go
from datetime import datetime


API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="ToxiGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom interface styling
st.markdown("""
<style>
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background: #111C2D;
        border: 1px solid #263549;
        border-radius: 14px;
        padding: 20px;
    }

    .hero {
        background: linear-gradient(
            120deg, #111C2D, #103B40
        );
        border: 1px solid #234C53;
        border-radius: 20px;
        padding: 30px;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: #2DD4BF;
        font-size: 42px;
        margin: 0;
    }

    .hero p {
        color: #A8B8CC;
        font-size: 16px;
        margin-top: 10px;
    }

    .stButton > button {
        border-radius: 10px;
        min-height: 45px;
        font-weight: 600;
    }

    .footer {
        text-align: center;
        color: #8493AA;
        padding: 25px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# Session state
if "comment" not in st.session_state:
    st.session_state.comment = ""

if "result" not in st.session_state:
    st.session_state.result = None

if "history" not in st.session_state:
    st.session_state.history = []

if "error" not in st.session_state:
    st.session_state.error = None


# Check backend availability
def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )
        response.raise_for_status()
        return True, response.json().get(
            "model_loaded", False
        )

    except (requests.RequestException, ValueError):
        return False, False


# Clear current analysis
def clear_comment():
    st.session_state.comment = ""
    st.session_state.result = None
    st.session_state.error = None


# Send comment to FastAPI
def analyze_comment(comment):

    response = requests.post(
        f"{API_URL}/predict",
        json={"comment": comment},
        timeout=60
    )

    if response.status_code == 503:
        raise RuntimeError(
            "The trained BERT model is not available yet."
        )

    if response.status_code == 422:
        raise RuntimeError(
            "Please enter a valid comment."
        )

    response.raise_for_status()

    return response.json()


api_online, model_loaded = check_api()


# Sidebar
with st.sidebar:

    st.title("🛡️ ToxiGuard AI")

    st.caption("AI-powered content moderation")

    st.divider()

    st.subheader("System status")

    if api_online:
        st.success("API connected")
    else:
        st.error("API offline")

    if model_loaded:
        st.success("BERT model loaded")
    else:
        st.warning("BERT model unavailable")

    st.button(
        "Refresh connection",
        use_container_width=True
    )

    st.divider()

    st.subheader("Model information")

    st.write("**Architecture:** BERT")
    st.write("**Task:** Multi-label classification")
    st.write("**Categories:** 6")
    st.write("**Maximum tokens:** 128")
    st.write("**Thresholds:** Optimized")

    st.divider()

    st.subheader("Technology stack")

    st.caption("PyTorch · Transformers")
    st.caption("FastAPI · Streamlit · Plotly")

    st.link_button(
        "API Documentation",
        f"{API_URL}/docs",
        use_container_width=True
    )


# Main header
st.markdown("""
<div class="hero">
    <h1>🛡️ ToxiGuard AI</h1>
    <p>
        Intelligent Toxic Comment & Hate Speech Detection
        powered by BERT.
    </p>
</div>
""", unsafe_allow_html=True)


# Overview cards
col1, col2, col3 = st.columns(3)

col1.metric("AI Model", "BERT")
col2.metric("Toxicity Categories", "6")
col3.metric("Maximum Tokens", "128")

st.write("")


# Application tabs
analyzer_tab, history_tab, about_tab = st.tabs([
    "Comment Analyzer",
    "Analysis History",
    "About the Model"
])


with analyzer_tab:

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.subheader("Comment Analyzer")

        st.caption(
            "Enter a comment to identify potentially "
            "harmful language."
        )

        comment = st.text_area(
            "Your comment",
            key="comment",
            height=220,
            max_chars=10000,
            placeholder="Type or paste a comment here..."
        )

        st.caption(f"{len(comment):,} / 10,000 characters")

        analyze_col, clear_col = st.columns([3, 1])

        with analyze_col:

            analyze = st.button(
                "Analyze Comment",
                type="primary",
                use_container_width=True
            )

        with clear_col:

            st.button(
                "Clear",
                on_click=clear_comment,
                use_container_width=True
            )

        if analyze:

            st.session_state.result = None
            st.session_state.error = None

            if not comment.strip():

                st.session_state.error = (
                    "Please enter a comment first."
                )

            else:

                try:

                    with st.spinner("Analyzing comment..."):

                        result = analyze_comment(comment)

                        st.session_state.result = result

                        st.session_state.history.insert(
                            0,
                            {
                                "time": datetime.now().strftime(
                                    "%H:%M:%S"
                                ),
                                "comment": comment,
                                "result": (
                                    "Flagged"
                                    if result["is_toxic"]
                                    else "Not flagged"
                                ),
                                "categories": ", ".join(
                                    result["detected_labels"]
                                ) or "None",
                                "inference_ms": result[
                                    "inference_time_ms"
                                ]
                            }
                        )

                except requests.ConnectionError:

                    st.session_state.error = (
                        "Cannot connect to the API. "
                        "Make sure FastAPI is running."
                    )

                except requests.Timeout:

                    st.session_state.error = (
                        "The prediction request timed out."
                    )

                except requests.RequestException:

                    st.session_state.error = (
                        "The API returned an error."
                    )

                except (RuntimeError, ValueError) as error:

                    st.session_state.error = str(error)

        if st.session_state.error:

            st.error(st.session_state.error)

        st.info(
            "BERT evaluates up to 128 tokens. "
            "Longer comments may be truncated."
        )


    with right:

        st.subheader("Analysis Results")

        result = st.session_state.result

        if result is None:

            st.caption("Waiting for analysis")

            for label in [
                "Toxic",
                "Severe Toxic",
                "Obscene",
                "Threat",
                "Insult",
                "Identity Hate"
            ]:

                st.write(f"**{label}** — Not analyzed")
                st.progress(0)

            st.caption(
                "Empty bars are placeholders, "
                "not model predictions."
            )

        else:

            if result["is_toxic"]:

                st.error("Potentially harmful content detected")

            else:

                st.success("No toxicity categories flagged")

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Detected Categories",
                f"{len(result['detected_labels'])} / 6"
            )

            metric2.metric(
                "Inference Time",
                f"{result['inference_time_ms']:.2f} ms"
            )

            for item in result["predictions"]:

                label = item["label"].replace(
                    "_", " "
                ).title()

                probability = item["probability"]
                threshold = item["threshold"]

                status = (
                    "Detected"
                    if item["detected"]
                    else "Not detected"
                )

                st.write(
                    f"**{label} — {probability:.2%}**"
                )

                st.progress(float(probability))

                st.caption(
                    f"Threshold: {threshold:.2%} | {status}"
                )


    # Interactive probability chart
    if st.session_state.result is not None:

        st.divider()

        st.subheader("Probability vs. Threshold")

        predictions = st.session_state.result[
            "predictions"
        ]

        labels = [
            item["label"].replace("_", " ").title()
            for item in predictions
        ]

        scores = [
            item["probability"] * 100
            for item in predictions
        ]

        thresholds = [
            item["threshold"] * 100
            for item in predictions
        ]

        colors = [
            "#F87171" if item["detected"]
            else "#2DD4BF"
            for item in predictions
        ]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=labels,
            y=scores,
            name="Model score",
            marker_color=colors
        ))

        fig.add_trace(go.Scatter(
            x=labels,
            y=thresholds,
            name="Optimized threshold",
            mode="markers+lines",
            line=dict(
                color="#FBBF24",
                dash="dash"
            )
        ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#090F1C",
            plot_bgcolor="#111C2D",
            yaxis=dict(
                range=[0, 100],
                title="Percentage (%)"
            ),
            height=400,
            legend=dict(orientation="h"),
            margin=dict(l=20, r=20, t=30, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


with history_tab:

    st.subheader("Analysis History")

    st.caption(
        "History is stored only in the current session."
    )

    if st.session_state.history:

        st.dataframe(
            st.session_state.history,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info("No comments have been analyzed yet.")


with about_tab:

    st.subheader("About BERT")

    st.write(
        "BERT is a transformer-based language model "
        "fine-tuned to detect multiple categories "
        "of toxic comments and hate speech."
    )

    st.subheader("Supported categories")

    categories = {
        "Toxic": "Generally harmful or offensive language.",
        "Severe Toxic": "Extremely hostile language.",
        "Obscene": "Profanity or vulgar expressions.",
        "Threat": "Expressions of intended harm.",
        "Insult": "Personal attacks or degrading remarks.",
        "Identity Hate": "Hateful language targeting identity."
    }

    for name, description in categories.items():

        with st.expander(name):

            st.write(description)

    st.subheader("Limitations")

    st.write(
        "The model can produce false positives and "
        "false negatives. Its predictions should assist "
        "human moderation, not replace human judgment."
    )


st.divider()

st.caption(
    "AI-generated classifications may be incorrect. "
    "A comment that is not flagged is not necessarily safe."
)

st.markdown("""
<div class="footer">
    ToxiGuard AI | Toxic Comment & Hate Speech Detection
    <br>
    Powered by BERT, PyTorch, FastAPI and Streamlit
</div>
""", unsafe_allow_html=True)
