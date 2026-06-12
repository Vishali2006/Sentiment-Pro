import io
import random
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud


st.set_page_config(
    page_title="Sentiment Pro",
    page_icon="SP",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --bg: #080d18;
    --panel: rgba(17, 25, 43, 0.78);
    --border: rgba(148, 163, 184, 0.18);
    --border-strong: rgba(96, 165, 250, 0.36);
    --text: #e5eefc;
    --muted: #91a3bb;
    --positive: #10b981;
    --negative: #ef4444;
    --neutral: #8b95a7;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    color: var(--text);
    background:
        radial-gradient(circle at 20% 0%, rgba(59, 130, 246, 0.18), transparent 32%),
        radial-gradient(circle at 88% 14%, rgba(34, 211, 238, 0.10), transparent 28%),
        linear-gradient(135deg, #070b14 0%, #0b1020 48%, #080d18 100%);
}

.main .block-container {
    max-width: 1180px;
    padding: 0.45rem 2.2rem 2rem;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 24, 0.72);
}

[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.98) 0%, rgba(17, 24, 39, 0.98) 50%, rgba(12, 17, 30, 0.98) 100%);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] > div {
    padding: 1.15rem 0.85rem;
}

section[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

[data-testid="stSidebar"] hr,
.main hr {
    border-color: var(--border);
    margin: 1.15rem 0;
}

.brand-card {
    padding: 1.25rem 1rem;
    border: 1px solid var(--border);
    border-radius: 18px;
    background: linear-gradient(145deg, rgba(59, 130, 246, 0.14), rgba(15, 23, 42, 0.72));
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.28);
    text-align: center;
}

.brand-icon {
    width: 48px;
    height: 48px;
    display: inline-grid;
    place-items: center;
    margin-bottom: 0.7rem;
    border-radius: 16px;
    background: linear-gradient(135deg, #60a5fa, #22d3ee);
    box-shadow: 0 12px 28px rgba(59, 130, 246, 0.28);
    color: #06101f !important;
    font-size: 1.1rem;
    font-weight: 900;
}

.brand-title {
    font-size: 1.35rem;
    font-weight: 900;
    letter-spacing: 0;
}

.brand-subtitle {
    margin-top: 0.25rem;
    color: var(--muted) !important;
    font-size: 0.82rem;
    font-weight: 500;
}

[data-testid="stSidebar"] .stRadio > div {
    gap: 0.45rem;
}

[data-testid="stSidebar"] .stRadio label {
    min-height: 48px;
    padding: 0.72rem 0.85rem;
    border: 1px solid transparent;
    border-radius: 14px;
    background: rgba(148, 163, 184, 0.08);
    transition: transform 160ms ease, background 160ms ease, border 160ms ease, box-shadow 160ms ease;
}

[data-testid="stSidebar"] .stRadio label:hover {
    transform: translateX(3px);
    border-color: rgba(96, 165, 250, 0.38);
    background: rgba(59, 130, 246, 0.16);
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.26);
}

.sidebar-note {
    margin-top: 1.1rem;
    padding: 1rem;
    border: 1px solid var(--border);
    border-radius: 16px;
    background: rgba(15, 23, 42, 0.58);
    font-size: 0.82rem;
    line-height: 1.7;
    color: #c9d6e8 !important;
}

.hero {
    padding: 0.15rem 0 0.85rem;
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.65rem;
    border: 1px solid rgba(96, 165, 250, 0.28);
    border-radius: 999px;
    background: rgba(59, 130, 246, 0.10);
    color: #a9d5ff;
    font-size: 0.78rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
}

.page-title {
    margin: 0;
    color: #f8fbff;
    font-size: clamp(1.8rem, 3vw, 2.75rem);
    font-weight: 900;
    letter-spacing: 0;
}

.page-subtitle {
    max-width: 720px;
    margin: 0.55rem 0 0;
    color: var(--muted);
    font-size: 1rem;
}

.section-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin: 0.4rem 0 0.9rem;
    color: #f5f9ff;
    font-size: 1.03rem;
    font-weight: 800;
    letter-spacing: 0;
}

.section-header:after {
    content: "";
    height: 1px;
    flex: 1;
    background: linear-gradient(90deg, rgba(96, 165, 250, 0.35), transparent);
}

.metric-card {
    min-height: 114px;
    padding: 1rem;
    border: 1px solid var(--border);
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.58));
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.20);
}

.metric-label {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.metric-value {
    margin-top: 0.45rem;
    color: #ffffff;
    font-size: 1.85rem;
    font-weight: 900;
    line-height: 1;
}

.metric-help {
    margin-top: 0.45rem;
    color: #9eb0c7;
    font-size: 0.8rem;
}

.badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 132px;
    padding: 0.72rem 1.1rem;
    border-radius: 999px;
    color: #fff;
    font-weight: 900;
    letter-spacing: 0;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.24);
}

.badge-positive { background: linear-gradient(135deg, #10b981, #059669); }
.badge-negative { background: linear-gradient(135deg, #f43f5e, #dc2626); }
.badge-neutral { background: linear-gradient(135deg, #94a3b8, #64748b); }

.smart-box {
    border: 1px solid rgba(96, 165, 250, 0.32);
    border-left: 4px solid #60a5fa;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.18), rgba(34, 211, 238, 0.08));
    color: #dbeafe;
    padding: 1rem 1.1rem;
    box-shadow: 0 16px 38px rgba(37, 99, 235, 0.12);
}

.info-strip {
    border: 1px solid rgba(96, 165, 250, 0.22);
    border-radius: 16px;
    background: rgba(14, 116, 144, 0.14);
    color: #b7dcff;
    padding: 0.9rem 1rem;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #72839a;
    font-size: 0.82rem;
    padding: 1rem 0 0.4rem;
}

.stTextArea textarea,
.stTextInput input {
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    border-radius: 16px !important;
    background: rgba(15, 23, 42, 0.78) !important;
    color: #f8fbff !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: rgba(96, 165, 250, 0.62) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.16) !important;
}

.stButton > button,
.stDownloadButton > button {
    border: 1px solid rgba(147, 197, 253, 0.34) !important;
    border-radius: 14px !important;
    background: linear-gradient(135deg, #3b82f6, #1d4ed8) !important;
    color: white !important;
    font-weight: 800 !important;
    padding: 0.72rem 1.05rem !important;
    box-shadow: 0 14px 32px rgba(37, 99, 235, 0.28) !important;
    transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    filter: brightness(1.08) !important;
    box-shadow: 0 18px 42px rgba(37, 99, 235, 0.38) !important;
}

[data-testid="stFileUploader"] section {
    border: 1px dashed rgba(147, 197, 253, 0.38) !important;
    border-radius: 18px !important;
    background: rgba(15, 23, 42, 0.72) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
}

[data-testid="stMetric"] {
    padding: 0.9rem;
    border: 1px solid var(--border);
    border-radius: 16px;
    background: rgba(15, 23, 42, 0.72);
}

[data-testid="stMetricValue"] {
    color: #fff;
    font-weight: 900;
}

[data-testid="stAlert"] {
    border-radius: 16px;
    border: 1px solid var(--border);
}

@media (max-width: 900px) {
    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .metric-card {
        min-height: auto;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_analyzer():
    return SentimentIntensityAnalyzer()


vader = load_analyzer()


def get_sentiment(text):
    v = vader.polarity_scores(text)
    tb = TextBlob(text).sentiment
    score = (v["compound"] * 0.7) + (tb.polarity * 0.3)

    lowered = f" {text.lower()} "
    strong_negative_phrases = [
        "don't like",
        "dont like",
        "do not like",
        "didn't like",
        "didnt like",
        "not good",
        "not nice",
        "not worth",
        "waste of time",
        "what's wrong",
        "whats wrong",
    ]
    negative_terms = [
        " mid ",
        "bad",
        "boring",
        "poor",
        "worst",
        "hate",
        "wrong",
        "disappointed",
        "overrated",
    ]
    positive_terms = [
        "good",
        "great",
        "love",
        "best",
        "amazing",
        "excellent",
        "praising",
        "praise",
    ]

    strong_negative_hit = any(phrase in lowered for phrase in strong_negative_phrases)
    negative_hits = sum(1 for term in negative_terms if term in lowered)
    positive_hits = sum(1 for term in positive_terms if term in lowered)

    if strong_negative_hit:
        score = min(score, -0.35)
    elif negative_hits > positive_hits:
        score = min(score, -0.12)
    elif negative_hits and positive_hits and score > 0.25:
        score = min(score, -0.08)

    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return label, score, v, tb


def get_emotion(text, score):
    t = text.lower()
    emotions = {
        "Joy": ["happy", "love", "excited", "amazing", "fantastic", "great", "awesome", "wonderful", "yay", "best", "celebrate"],
        "Anger": ["angry", "hate", "furious", "worst", "terrible", "horrible", "disgusting", "stupid", "mad", "rage"],
        "Sadness": ["sad", "cry", "miss", "lonely", "hurt", "broken", "unhappy", "depressed", "disappointed", "tears", "mid", "boring", "don't like", "dont like", "do not like"],
        "Fear": ["scared", "worried", "anxious", "nervous", "panic", "afraid", "stress", "terrified", "doubt"],
    }

    counts = {emotion: sum(1 for word in words if word in t) for emotion, words in emotions.items()}
    top = max(counts, key=counts.get)

    if counts[top] == 0:
        if score >= 0.4:
            return "Joy"
        if score <= -0.4:
            return "Anger"
        if score <= -0.1:
            return "Sadness"
        return "Neutral"

    return top


def smart_response(sentiment, emotion):
    pool = {
        ("Positive", "Joy"): ["Love the positivity. Keep spreading good vibes.", "This has a strong positive tone. Great post."],
        ("Positive", "Neutral"): ["Thanks for sharing. This sounds positive overall.", "Nice update. The tone looks good."],
        ("Negative", "Anger"): ["This sounds frustrated. A calm support response would help.", "The message feels angry. Acknowledge the issue and offer help."],
        ("Negative", "Sadness"): ["This sounds negative or disappointed. A supportive reply would be best.", "The tone feels low. Respond with empathy and care."],
        ("Negative", "Fear"): ["This sounds worried. Reassure the user and give clear next steps.", "The message shows concern. A helpful response should reduce uncertainty."],
        ("Neutral", "Neutral"): ["This looks neutral. A simple acknowledgement works well.", "The tone is balanced. You can reply politely and briefly."],
        ("Neutral", "Joy"): ["The wording feels cheerful but mostly neutral overall.", "Light positive tone detected. Keep the reply friendly."],
        ("Neutral", "Sadness"): ["There may be a mild negative tone. A gentle reply would fit.", "This is mostly neutral, but a supportive response is safer."],
    }

    return random.choice(pool.get((sentiment, emotion), ["Thanks for sharing your thoughts."]))


def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        margin=dict(t=30, b=30, l=30, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.25)",
        font=dict(color="#dbe7f5", family="Inter"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.18)"),
    )
    return fig


def make_gauge(score):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"size": 46, "color": "#dbeafe"}},
            gauge={
                "axis": {"range": [-1, 1], "tickwidth": 1, "tickcolor": "#8aa0ba"},
                "bar": {"color": "#60a5fa", "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.2)",
                "borderwidth": 0,
                "steps": [
                    {"range": [-1, -0.05], "color": "rgba(239, 68, 68, 0.22)"},
                    {"range": [-0.05, 0.05], "color": "rgba(148, 163, 184, 0.18)"},
                    {"range": [0.05, 1], "color": "rgba(16, 185, 129, 0.24)"},
                ],
                "threshold": {
                    "line": {"color": "#22d3ee", "width": 4},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=220,
        margin=dict(t=18, b=0, l=22, r=22),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbeafe", "family": "Inter"},
    )
    return fig


def hero(title, subtitle, eyebrow):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def metric_card(label, value, help_text=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <div class="brand-icon">SP</div>
            <div class="brand-title">Sentiment Pro</div>
            <div class="brand-subtitle">Social media intelligence dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Single Analysis",
            "Bulk CSV Analysis",
            "Weekly / Monthly Insights",
            "Download Results",
        ],
        label_visibility="collapsed",
    )

    st.markdown(
        """
        <div class="sidebar-note">
            <b>Built with</b><br>
            VADER Sentiment<br>
            TextBlob NLP<br>
            Plotly Charts<br>
            Streamlit UI<br><br>
            <b>Offline friendly</b><br>
            No API keys or paid services.
        </div>
        <div style="text-align:center; color:#72839a; font-size:0.78rem; margin-top:1rem;">
            Internship demo build
        </div>
        """,
        unsafe_allow_html=True,
    )


plot_config = {"displayModeBar": False, "responsive": True}


if page == "Single Analysis":
    hero(
        "Social Media Sentiment Analysis",
        "Analyze a post, detect its emotional tone, and generate a quick response for social media workflows.",
        "Live NLP Console",
    )

    user_text = st.text_area(
        "Enter any social media text, tweet, comment or review",
        placeholder="Example: Just had the best day ever.",
        height=132,
    )

    cta_col, hint_col = st.columns([1.05, 4])
    with cta_col:
        go_btn = st.button("Analyze", use_container_width=True)
    with hint_col:
        st.caption("Tip: try one positive, one angry, and one neutral sentence during your demo.")

    if go_btn and user_text.strip():
        sentiment, score, v_scores, tb_scores = get_sentiment(user_text)
        emotion = get_emotion(user_text, score)
        reply = smart_response(sentiment, emotion)

        section("Analysis Results")
        col_left, col_right = st.columns([1.05, 1], gap="large")

        with col_left:
            top1, top2 = st.columns(2)

            with top1:
                st.markdown("**Overall Sentiment**")
                st.markdown(
                    f'<span class="badge badge-{sentiment.lower()}">{sentiment}</span>',
                    unsafe_allow_html=True,
                )

            with top2:
                st.markdown("**Detected Emotion**")
                st.markdown(
                    f"<h2 style='margin:.35rem 0 0; color:#fff;'>{emotion}</h2>",
                    unsafe_allow_html=True,
                )

            m1, m2, m3 = st.columns(3)

            with m1:
                metric_card("Score", f"{score:.3f}", "Blended VADER + TextBlob")
            with m2:
                metric_card("Polarity", f"{tb_scores.polarity:.3f}", "TextBlob polarity")
            with m3:
                metric_card("Subjectivity", f"{tb_scores.subjectivity:.3f}", "Opinion intensity")

        with col_right:
            st.plotly_chart(make_gauge(score), use_container_width=True, config=plot_config)

        section("Smart Response")
        st.markdown(
            f'<div class="smart-box"><b>Suggested reply</b><br><br>{reply}</div>',
            unsafe_allow_html=True,
        )

        section("VADER Breakdown")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Positive", f"{v_scores['pos']:.3f}")
        v2.metric("Neutral", f"{v_scores['neu']:.3f}")
        v3.metric("Negative", f"{v_scores['neg']:.3f}")
        v4.metric("Compound", f"{v_scores['compound']:.3f}")

    elif go_btn:
        st.warning("Please enter some text first.")


elif page == "Bulk CSV Analysis":
    hero(
        "Bulk CSV Analysis",
        "Upload social media posts, classify each row, and inspect the overall sentiment and emotion distribution.",
        "Dataset Workspace",
    )

    st.markdown(
        '<div class="info-strip">Your CSV must include a text column. A date column is optional for weekly and monthly insights.</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)

        if "text" not in df.columns:
            st.error("CSV must have a column named 'text'.")
        else:
            st.success(f"Loaded {len(df)} posts.")

            with st.spinner("Analyzing all posts..."):
                results = []
                for post in df["text"].astype(str):
                    s, sc, _, _ = get_sentiment(post)
                    e = get_emotion(post, sc)
                    results.append(
                        {
                            "text": post,
                            "sentiment": s,
                            "emotion": e,
                            "score": round(sc, 3),
                        }
                    )

                result_df = pd.DataFrame(results)

            if "date" in df.columns:
                result_df["date"] = pd.to_datetime(df["date"], errors="coerce")

            st.session_state["result_df"] = result_df

            counts = result_df["sentiment"].value_counts()
            total = len(result_df)

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                metric_card("Total Posts", f"{total:,}", "Rows analyzed")
            with c2:
                metric_card("Positive", f"{counts.get('Positive', 0):,}", "Supportive or happy")
            with c3:
                metric_card("Neutral", f"{counts.get('Neutral', 0):,}", "Balanced tone")
            with c4:
                metric_card("Negative", f"{counts.get('Negative', 0):,}", "Needs attention")

            section("Results Preview")
            st.dataframe(result_df.head(20), use_container_width=True, hide_index=True)

            chart_col1, chart_col2 = st.columns(2, gap="large")
            colors = {"Positive": "#10b981", "Neutral": "#8b95a7", "Negative": "#ef4444"}

            with chart_col1:
                section("Sentiment Distribution")
                fig = px.pie(
                    values=counts.values,
                    names=counts.index,
                    color=counts.index,
                    color_discrete_map=colors,
                    hole=0.58,
                )
                fig.update_traces(
                    textfont_color="#ffffff",
                    marker=dict(line=dict(color="rgba(8,13,24,0.9)", width=2)),
                )
                fig.update_layout(
                    height=390,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#dbe7f5", family="Inter"),
                    legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                    margin=dict(t=15, b=35, l=15, r=15),
                )
                st.plotly_chart(fig, use_container_width=True, config=plot_config)

            with chart_col2:
                section("Emotion Breakdown")
                ecounts = result_df["emotion"].value_counts()
                fig2 = px.bar(
                    x=ecounts.index,
                    y=ecounts.values,
                    color=ecounts.index,
                    labels={"x": "Emotion", "y": "Count"},
                    color_discrete_sequence=["#60a5fa", "#f59e0b", "#ef4444", "#10b981", "#8b5cf6"],
                )
                fig2.update_layout(showlegend=False)
                st.plotly_chart(chart_layout(fig2, 390), use_container_width=True, config=plot_config)

            section("Word Cloud")
            all_text = " ".join(result_df["text"].tolist())
            wc = WordCloud(
                width=1100,
                height=390,
                background_color="#0f172a",
                colormap="Blues",
                max_words=150,
                contour_width=1,
                contour_color="#1e293b",
            ).generate(all_text)

            fig3, ax = plt.subplots(figsize=(12, 4.4), facecolor="#0f172a")
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig3, use_container_width=True)


elif page == "Weekly / Monthly Insights":
    hero(
        "Weekly / Monthly Insights",
        "Track mood shifts over time and summarize recent sentiment patterns from uploaded data.",
        "Trend Intelligence",
    )

    if "result_df" not in st.session_state or "date" not in st.session_state["result_df"].columns:
        st.warning("Please upload a CSV with a date column in Bulk Analysis first.")
    else:
        df = st.session_state["result_df"].dropna(subset=["date"]).copy()
        df["week"] = df["date"].dt.to_period("W").astype(str)
        df["month"] = df["date"].dt.to_period("M").astype(str)

        view = st.radio("View by", ["Weekly", "Monthly"], horizontal=True)
        group_col = "week" if view == "Weekly" else "month"

        grouped = df.groupby([group_col, "sentiment"]).size().reset_index(name="count")

        fig = px.bar(
            grouped,
            x=group_col,
            y="count",
            color="sentiment",
            color_discrete_map={
                "Positive": "#10b981",
                "Neutral": "#8b95a7",
                "Negative": "#ef4444",
            },
            barmode="group",
        )

        section(f"{view} Sentiment Trend")
        st.plotly_chart(chart_layout(fig, 420), use_container_width=True, config=plot_config)

        section("Mood Summary")
        for period in df[group_col].unique()[-4:]:
            period_df = df[df[group_col] == period]
            top = period_df["sentiment"].value_counts().idxmax()
            pct = round((period_df["sentiment"].value_counts().max() / len(period_df)) * 100)

            if top == "Negative":
                msg = f"**{period}:** {pct}% negative posts. People seem stressed, so this period needs attention."
            elif top == "Positive":
                msg = f"**{period}:** {pct}% positive posts. The overall mood looks strong."
            else:
                msg = f"**{period}:** {pct}% neutral posts. The conversation is mostly balanced."

            st.info(msg)


elif page == "Download Results":
    hero(
        "Download Results",
        "Review the complete analysis table and export a polished Excel file for submission or reporting.",
        "Export Center",
    )

    if "result_df" not in st.session_state:
        st.warning("No data yet. Please run Bulk CSV Analysis first.")
    else:
        df = st.session_state["result_df"]

        section("Full Results")
        st.dataframe(df, use_container_width=True, hide_index=True)

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Sentiment Results")
        buffer.seek(0)

        st.download_button(
            label="Download as Excel",
            data=buffer,
            file_name=f"sentiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


st.markdown(
    '<p class="footer">Sentiment Pro | Streamlit, VADER and TextBlob | Internship Project</p>',
    unsafe_allow_html=True,
)