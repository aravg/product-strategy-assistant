import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Inject OS system certificate store into Python SSL so the custom
# API gateway certificate is trusted by Python/httpx on all platforms.
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.tools.document_processor import DocumentProcessor
from backend.tools.vector_store import VectorStore
from backend.graph.workflow import StrategyWorkflow
from backend.utils.pdf_generator import generate_pdf_report

# ─────────────────────────── Page Config ────────────────────────────────────
st.set_page_config(
    page_title="Product Strategy AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── CSS ────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
    min-height: 100vh;
}

/* ── Hide default header ── */
header[data-testid="stHeader"] { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.5rem !important;
    transition: all 0.3s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(79,70,229,0.4) !important;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: rgba(255,255,255,0.05);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: white;
    margin: 0;
    line-height: 1.2;
    text-shadow: 0 2px 10px rgba(0,0,0,0.2);
}
.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.85);
    margin-top: 0.5rem;
    font-weight: 400;
}
.hero-badges {
    display: flex;
    gap: 0.6rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
}
.badge {
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    color: white;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    backdrop-filter: blur(10px);
}

/* ── Glass cards ── */
.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(20px);
    transition: all 0.3s ease;
    margin-bottom: 1rem;
}
.glass-card:hover {
    border-color: rgba(79,70,229,0.4);
    background: rgba(255,255,255,0.07);
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(79,70,229,0.2);
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, rgba(79,70,229,0.15), rgba(124,58,237,0.15));
    border: 1px solid rgba(79,70,229,0.3);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}
.metric-card:hover {
    border-color: rgba(79,70,229,0.6);
    box-shadow: 0 8px 30px rgba(79,70,229,0.25);
    transform: translateY(-3px);
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-size: 0.78rem;
    color: rgba(255,255,255,0.55);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
    font-weight: 500;
}

/* ── Agent cards ── */
.agent-card {
    background: rgba(255,255,255,0.03);
    border-left: 4px solid #4f46e5;
    border-radius: 0 12px 12px 0;
    padding: 1rem 1.5rem;
    margin-bottom: 0.8rem;
}
.agent-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #a78bfa;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.3rem;
}

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 1.2rem;
}
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: white;
}
.section-line {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(79,70,229,0.6), transparent);
}

/* ── Chat bubbles ── */
.chat-user {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    border-radius: 18px 18px 4px 18px;
    padding: 0.8rem 1.2rem;
    color: white;
    margin-left: 20%;
    margin-bottom: 0.7rem;
    font-size: 0.92rem;
    box-shadow: 0 4px 15px rgba(79,70,229,0.3);
}
.chat-assistant {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 18px 18px 18px 4px;
    padding: 0.8rem 1.2rem;
    color: #e2e8f0;
    margin-right: 20%;
    margin-bottom: 0.7rem;
    font-size: 0.92rem;
}

/* ── Upload area ── */
[data-testid="stFileUploader"] {
    background: rgba(79,70,229,0.08) !important;
    border: 2px dashed rgba(79,70,229,0.4) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(79,70,229,0.8) !important;
    background: rgba(79,70,229,0.12) !important;
}
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #000000 !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(255,255,255,0.08);
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: rgba(255,255,255,0.5) !important;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 0.5rem 1.2rem;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(79,70,229,0.4) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #059669, #10b981) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* ── Text inputs ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
    color: white !important;
    caret-color: #a78bfa !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: rgba(79,70,229,0.7) !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.2) !important;
}

/* ── Expanders ── */
details {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    margin-bottom: 0.7rem !important;
}
summary {
    color: #a78bfa !important;
    font-weight: 600 !important;
    padding: 0.8rem 1rem !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #4f46e5, #7c3aed, #db2777) !important;
    border-radius: 10px !important;
}

/* ── Markdown text ── */
.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #cbd5e1 !important;
}
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: #a78bfa !important;
}
.stMarkdown code {
    background: rgba(79,70,229,0.2) !important;
    color: #a78bfa !important;
    border-radius: 4px !important;
}

/* ── Success / Info / Warning ── */
.stAlert {
    border-radius: 10px !important;
    border: none !important;
}

/* ── Selectbox / Multiselect ── */
[data-baseweb="select"] {
    background: rgba(255,255,255,0.06) !important;
}
[data-baseweb="select"] * {
    color: white !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
::-webkit-scrollbar-thumb {
    background: rgba(79,70,229,0.4);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(79,70,229,0.7); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── Session State ──────────────────────────────────
def init_session():
    defaults = {
        "vector_store": None,
        "workflow": None,
        "analysis": {},
        "file_names": [],
        "raw_summaries": [],
        "chat_history": [],
        "analysis_running": False,
        "analysis_done": False,
        "uploaded_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─────────────────────────── Helpers ────────────────────────────────────────
def get_vs() -> VectorStore:
    if st.session_state.vector_store is None:
        st.session_state.vector_store = VectorStore()
    return st.session_state.vector_store


def get_workflow() -> StrategyWorkflow:
    vs = get_vs()
    if st.session_state.workflow is None:
        st.session_state.workflow = StrategyWorkflow(vs)
    return st.session_state.workflow


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1", family="Inter"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
    margin=dict(l=0, r=0, t=30, b=0),
)
PALETTE = ["#4f46e5", "#7c3aed", "#db2777", "#059669", "#d97706", "#0891b2", "#dc2626", "#16a34a"]


# ─────────────────────────── Sidebar ────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1.2rem 0 0.5rem'>
        <div style='font-size:2.5rem'>🎯</div>
        <div style='font-size:1.1rem; font-weight:700; color:white'>Strategy AI</div>
        <div style='font-size:0.72rem; color:rgba(255,255,255,0.45); margin-top:2px'>
            Powered by GPT-4o Mini · LangGraph
        </div>
    </div>
    <hr style='border-color:rgba(255,255,255,0.1); margin:0.8rem 0'>
    """, unsafe_allow_html=True)

    st.markdown("**📁 Upload Data Sources**")
    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["csv", "pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⚡ Process Files", use_container_width=True):
            processor = DocumentProcessor()
            vs = get_vs()
            vs.clear()
            st.session_state.vector_store = VectorStore()
            st.session_state.workflow = None
            st.session_state.analysis = {}
            st.session_state.analysis_done = False

            all_summaries = []
            df_list = []

            with st.spinner("Processing files..."):
                for uf in uploaded_files:
                    file_bytes = uf.read()
                    docs, summary = processor.process_file(file_bytes, uf.name)
                    get_vs().add_documents(docs)
                    all_summaries.append(f"=== {uf.name} ===\n{summary}")

                    if uf.name.endswith(".csv"):
                        import io
                        try:
                            df_list.append(pd.read_csv(io.BytesIO(file_bytes)))
                        except Exception:
                            pass

            st.session_state.file_names = [f.name for f in uploaded_files]
            st.session_state.raw_summaries = all_summaries
            st.session_state.uploaded_df = pd.concat(df_list, ignore_index=True) if df_list else None
            st.success(f"✅ {len(uploaded_files)} file(s) ready")

    st.markdown("<hr style='border-color:rgba(255,255,255,0.1); margin:0.8rem 0'>", unsafe_allow_html=True)

    if st.session_state.file_names:
        if st.button("🚀 Run Full Analysis", use_container_width=True):
            st.session_state.analysis_running = True

    if st.button("📂 Load Sample Data", use_container_width=True):
        sample_path = Path(__file__).parent / "sample_data" / "Sample Sales Data.csv"
        if sample_path.exists():
            processor = DocumentProcessor()
            vs = VectorStore()
            st.session_state.vector_store = vs
            st.session_state.workflow = None
            st.session_state.analysis = {}
            st.session_state.analysis_done = False

            with open(sample_path, "rb") as f:
                raw_bytes = f.read()
            docs, summary = processor.process_file(raw_bytes, "Sample Sales Data.csv")
            vs.add_documents(docs)

            import io
            df = pd.read_csv(io.BytesIO(raw_bytes))
            st.session_state.uploaded_df = df
            st.session_state.file_names = ["Sample Sales Data.csv"]
            st.session_state.raw_summaries = [f"=== Sample Sales Data.csv ===\n{summary}"]
            st.success("✅ Sample data loaded!")
        else:
            st.warning("Sample file not found. Please upload data manually.")

    if st.session_state.analysis_done:
        st.markdown("<hr style='border-color:rgba(255,255,255,0.1); margin:0.8rem 0'>", unsafe_allow_html=True)
        pdf_bytes = generate_pdf_report(st.session_state.analysis, st.session_state.file_names)
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_bytes,
            file_name="product_strategy_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.1); margin:0.8rem 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.7rem; color:rgba(255,255,255,0.3); line-height:1.6'>
        <b style='color:rgba(255,255,255,0.5)'>Agents</b><br>
        🧠 Customer Feedback<br>
        📈 Market Research<br>
        🏆 Competitor Analysis<br>
        🔷 SWOT Analysis<br>
        ⚡ Feature Prioritization<br>
        🎯 Strategy Recommendation<br>
        📋 Executive Report
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────── Run Analysis ───────────────────────────────────
if st.session_state.analysis_running and not st.session_state.analysis_done:
    st.session_state.analysis_running = False

    combined_summary = "\n\n".join(st.session_state.raw_summaries)
    wf = get_workflow()

    status_container = st.empty()
    progress_bar = st.progress(0)

    agent_steps = [
        "Customer Feedback Analysis",
        "Market Research Analysis",
        "Competitor Analysis",
        "SWOT Analysis",
        "Feature Prioritization",
        "Strategy Recommendations",
        "Executive Report",
    ]
    step_count = len(agent_steps)

    with status_container.container():
        st.markdown("""
        <div class='glass-card' style='border-left:4px solid #4f46e5'>
            <div style='color:#a78bfa; font-weight:700; font-size:1.1rem'>🤖 Multi-Agent Analysis Running</div>
            <div style='color:rgba(255,255,255,0.5); font-size:0.85rem; margin-top:0.3rem'>
                7 specialized AI agents are analyzing your data...
            </div>
        </div>
        """, unsafe_allow_html=True)

        agent_placeholders = []
        for i, name in enumerate(agent_steps):
            ph = st.empty()
            ph.markdown(f"⏳ **{name}** — waiting...", unsafe_allow_html=False)
            agent_placeholders.append((i, name, ph))

    def on_progress(msg: str):
        pass

    with st.spinner("Running analysis pipeline..."):
        result = wf.run(combined_summary, on_progress)

    # Update progress display
    for i, name, ph in agent_placeholders:
        ph.markdown(f"✅ **{name}** — complete")
    progress_bar.progress(100)

    st.session_state.analysis = {
        "customer_insights": result.get("customer_insights", ""),
        "market_insights": result.get("market_insights", ""),
        "competitor_analysis": result.get("competitor_analysis", ""),
        "swot_analysis": result.get("swot_analysis", ""),
        "feature_priorities": result.get("feature_priorities", ""),
        "strategy_recommendations": result.get("strategy_recommendations", ""),
        "executive_summary": result.get("executive_summary", ""),
    }
    st.session_state.analysis_done = True
    status_container.empty()
    st.rerun()


# ─────────────────────────── Hero Banner ────────────────────────────────────
st.markdown("""
<div class='hero-banner'>
    <div class='hero-title'>🎯 AI Product Strategy Assistant</div>
    <div class='hero-subtitle'>
        Multi-agent intelligence for data-driven product decisions
    </div>
    <div class='hero-badges'>
        <span class='badge'>🤖 LangGraph Multi-Agent</span>
        <span class='badge'>📊 GPT-4o Mini</span>
        <span class='badge'>🔍 RAG-Powered Chat</span>
        <span class='badge'>📄 PDF Export</span>
        <span class='badge'>🗂️ ChromaDB Vector Store</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────── Tabs ───────────────────────────────────────────
tab_upload, tab_dashboard, tab_analysis, tab_chat, tab_report = st.tabs([
    "🏠 Upload", "📊 Dashboard", "🔍 Analysis", "💬 Chat", "📋 Report"
])


# ═══════════════════════════ TAB 1: UPLOAD ═══════════════════════════════════
with tab_upload:
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("""
        <div class='section-header'>
            <span class='section-title'>How It Works</span>
            <div class='section-line'></div>
        </div>
        """, unsafe_allow_html=True)

        steps = [
            ("1", "#4f46e5", "Upload Data", "CSV sales data, PDFs, market research, feedback files"),
            ("2", "#7c3aed", "Process & Embed", "Documents are chunked and stored in ChromaDB vector database"),
            ("3", "#db2777", "Multi-Agent Analysis", "7 specialized agents analyze different business dimensions"),
            ("4", "#059669", "Get Insights", "Download executive PDF report or chat with your data"),
        ]
        for num, color, title, desc in steps:
            st.markdown(f"""
            <div class='glass-card' style='display:flex; align-items:flex-start; gap:1rem; padding:1rem 1.2rem'>
                <div style='width:32px; height:32px; border-radius:50%; background:{color};
                     display:flex; align-items:center; justify-content:center;
                     font-weight:800; color:white; font-size:0.9rem; flex-shrink:0'>{num}</div>
                <div>
                    <div style='color:white; font-weight:600; font-size:0.95rem'>{title}</div>
                    <div style='color:rgba(255,255,255,0.5); font-size:0.82rem; margin-top:2px'>{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='section-header'>
            <span class='section-title'>Agent Architecture</span>
            <div class='section-line'></div>
        </div>
        """, unsafe_allow_html=True)

        agents = [
            ("🧠", "Customer Feedback Agent", "#4f46e5"),
            ("📈", "Market Research Agent", "#7c3aed"),
            ("🏆", "Competitor Analysis Agent", "#db2777"),
            ("🔷", "SWOT Analysis Agent", "#0891b2"),
            ("⚡", "Feature Prioritization Agent", "#d97706"),
            ("🎯", "Strategy Recommendation Agent", "#059669"),
            ("📋", "Executive Report Agent", "#dc2626"),
        ]
        for icon, name, color in agents:
            st.markdown(f"""
            <div style='background:rgba(255,255,255,0.03); border-left:3px solid {color};
                 border-radius:0 8px 8px 0; padding:0.5rem 0.8rem; margin-bottom:0.4rem;
                 display:flex; align-items:center; gap:0.6rem'>
                <span style='font-size:1rem'>{icon}</span>
                <span style='color:#e2e8f0; font-size:0.85rem; font-weight:500'>{name}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class='section-header' style='margin-top:1.5rem'>
        <span class='section-title'>Supported File Formats</span>
        <div class='section-line'></div>
    </div>
    """, unsafe_allow_html=True)

    formats = [
        ("📊", "CSV / Excel", "Sales data, analytics, feature requests"),
        ("📄", "PDF", "Market research, reports, competitor documents"),
        ("📝", "TXT / MD", "Customer reviews, survey responses, notes"),
    ]
    fcols = st.columns(3)
    for i, (icon, fmt, desc) in enumerate(formats):
        with fcols[i]:
            st.markdown(f"""
            <div class='metric-card'>
                <div style='font-size:2rem'>{icon}</div>
                <div style='color:white; font-weight:700; margin-top:0.4rem'>{fmt}</div>
                <div style='font-size:0.78rem; color:rgba(255,255,255,0.5); margin-top:0.2rem'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    if st.session_state.file_names:
        st.markdown("""
        <div class='section-header' style='margin-top:1.5rem'>
            <span class='section-title'>Loaded Files</span>
            <div class='section-line'></div>
        </div>
        """, unsafe_allow_html=True)
        for fn in st.session_state.file_names:
            ext = fn.split(".")[-1].upper()
            color_map = {"CSV": "#059669", "PDF": "#dc2626", "TXT": "#0891b2", "MD": "#7c3aed"}
            c = color_map.get(ext, "#4f46e5")
            st.markdown(f"""
            <div style='background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
                 border-radius:8px; padding:0.5rem 1rem; margin-bottom:0.4rem;
                 display:flex; align-items:center; gap:0.8rem'>
                <span style='background:{c}; color:white; font-size:0.65rem; font-weight:700;
                     padding:2px 7px; border-radius:4px'>{ext}</span>
                <span style='color:#e2e8f0; font-size:0.88rem'>{fn}</span>
                <span style='color:#10b981; margin-left:auto; font-size:0.8rem'>✓ Ready</span>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════ TAB 2: DASHBOARD ════════════════════════════════
with tab_dashboard:
    df = st.session_state.uploaded_df

    if df is None:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:3rem'>
            <div style='font-size:3rem'>📊</div>
            <div style='color:white; font-size:1.2rem; font-weight:600; margin-top:1rem'>No Data Loaded</div>
            <div style='color:rgba(255,255,255,0.5); margin-top:0.5rem'>
                Upload a CSV file or load the sample data to see analytics
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── KPI Row ─────────────────────────────────────────────────────────
        total_rev = df["Revenue_USD"].sum() if "Revenue_USD" in df.columns else 0
        total_profit = df["Profit_USD"].sum() if "Profit_USD" in df.columns else 0
        total_units = df["Units_Sold"].sum() if "Units_Sold" in df.columns else 0
        avg_rating = df["Customer_Rating"].mean() if "Customer_Rating" in df.columns else 0
        total_customers = df["New_Customers"].sum() if "New_Customers" in df.columns else 0
        margin = (total_profit / total_rev * 100) if total_rev > 0 else 0

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        kpis = [
            (m1, f"${total_rev/1e6:.2f}M", "Total Revenue"),
            (m2, f"${total_profit/1e6:.2f}M", "Total Profit"),
            (m3, f"{total_units:,.0f}", "Units Sold"),
            (m4, f"{avg_rating:.2f} ⭐", "Avg Rating"),
            (m5, f"{total_customers:,.0f}", "New Customers"),
            (m6, f"{margin:.1f}%", "Profit Margin"),
        ]
        for col, val, label in kpis:
            with col:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-value'>{val}</div>
                    <div class='metric-label'>{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Row 1: Revenue by Category + Monthly Trend ──────────────────────
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Revenue by Category</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Category" in df.columns and "Revenue_USD" in df.columns:
                cat_df = df.groupby("Category")["Revenue_USD"].sum().reset_index()
                fig = px.pie(cat_df, names="Category", values="Revenue_USD",
                             color_discrete_sequence=PALETTE,
                             hole=0.5)
                fig.update_layout(**PLOTLY_LAYOUT, height=300)
                fig.update_traces(textinfo="label+percent", textfont_size=11,
                                  marker=dict(line=dict(color="#1a1a2e", width=2)))
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Monthly Revenue Trend</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Date" in df.columns and "Revenue_USD" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                monthly = df.groupby(df["Date"].dt.to_period("M"))["Revenue_USD"].sum().reset_index()
                monthly["Date"] = monthly["Date"].astype(str)
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=monthly["Date"], y=monthly["Revenue_USD"],
                    fill="tozeroy",
                    fillcolor="rgba(79,70,229,0.15)",
                    line=dict(color="#4f46e5", width=2.5),
                    mode="lines+markers",
                    marker=dict(size=7, color="#a78bfa"),
                ))
                fig2.update_layout(**PLOTLY_LAYOUT, height=300)
                st.plotly_chart(fig2, use_container_width=True)

        # ── Row 2: Top Products + Regional Performance ───────────────────────
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Top Products by Profit</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Product_Name" in df.columns and "Profit_USD" in df.columns:
                prod_df = df.groupby("Product_Name")["Profit_USD"].sum().reset_index().sort_values("Profit_USD", ascending=True)
                fig3 = go.Figure(go.Bar(
                    x=prod_df["Profit_USD"], y=prod_df["Product_Name"],
                    orientation="h",
                    marker_color=PALETTE[:len(prod_df)],
                    text=[f"${v/1000:.1f}k" for v in prod_df["Profit_USD"]],
                    textposition="outside",
                    textfont=dict(color="#e2e8f0", size=10),
                ))
                fig3.update_layout(**PLOTLY_LAYOUT, height=320)
                st.plotly_chart(fig3, use_container_width=True)

        with c4:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Regional Revenue</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Region" in df.columns and "Revenue_USD" in df.columns:
                reg_df = df.groupby("Region")["Revenue_USD"].sum().reset_index().sort_values("Revenue_USD")
                fig4 = px.bar(reg_df, x="Revenue_USD", y="Region", orientation="h",
                              color="Revenue_USD", color_continuous_scale=["#4f46e5", "#db2777"])
                fig4.update_layout(**PLOTLY_LAYOUT, height=320, coloraxis_showscale=False)
                st.plotly_chart(fig4, use_container_width=True)

        # ── Row 3: Rating Distribution + Return Rate ─────────────────────────
        c5, c6 = st.columns(2)
        with c5:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Customer Rating Distribution</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Customer_Rating" in df.columns:
                fig5 = px.histogram(df, x="Customer_Rating", nbins=20,
                                    color_discrete_sequence=["#7c3aed"])
                fig5.update_layout(**PLOTLY_LAYOUT, height=260)
                st.plotly_chart(fig5, use_container_width=True)

        with c6:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Return Rate by Product</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            if "Product_Name" in df.columns and "Returns" in df.columns and "Units_Sold" in df.columns:
                rr = df.groupby("Product_Name").agg(
                    Returns=("Returns", "sum"), Units=("Units_Sold", "sum")
                ).reset_index()
                rr["Return_Rate"] = rr["Returns"] / rr["Units"] * 100
                fig6 = px.bar(rr.sort_values("Return_Rate", ascending=False),
                              x="Product_Name", y="Return_Rate",
                              color="Return_Rate",
                              color_continuous_scale=["#059669", "#d97706", "#dc2626"],
                              text=[f"{v:.1f}%" for v in rr.sort_values("Return_Rate", ascending=False)["Return_Rate"]])
                fig6.update_traces(textposition="outside", textfont=dict(size=9))
                fig6.update_layout(**PLOTLY_LAYOUT, height=260, coloraxis_showscale=False,
                                   xaxis_tickangle=-30)
                st.plotly_chart(fig6, use_container_width=True)

        # ── Marketing ROI ────────────────────────────────────────────────────
        if "Marketing_Spend_USD" in df.columns and "Revenue_USD" in df.columns:
            st.markdown("""<div class='section-header'>
                <span class='section-title' style='font-size:1rem'>Marketing ROI by Category</span>
                <div class='section-line'></div></div>""", unsafe_allow_html=True)
            roi_df = df.groupby("Category").agg(
                Revenue=("Revenue_USD", "sum"),
                MarketingSpend=("Marketing_Spend_USD", "sum"),
            ).reset_index()
            roi_df["ROI"] = (roi_df["Revenue"] - roi_df["MarketingSpend"]) / roi_df["MarketingSpend"] * 100
            fig7 = px.bar(roi_df, x="Category", y="ROI", color="ROI",
                          color_continuous_scale=["#dc2626", "#d97706", "#059669"],
                          text=[f"{v:.0f}%" for v in roi_df["ROI"]])
            fig7.update_traces(textposition="outside", textfont=dict(size=11))
            fig7.update_layout(**PLOTLY_LAYOUT, height=280, coloraxis_showscale=False)
            st.plotly_chart(fig7, use_container_width=True)


# ═══════════════════════════ TAB 3: ANALYSIS ═════════════════════════════════
with tab_analysis:
    if not st.session_state.analysis_done:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:3rem'>
            <div style='font-size:3rem'>🤖</div>
            <div style='color:white; font-size:1.2rem; font-weight:600; margin-top:1rem'>
                Analysis Not Run Yet
            </div>
            <div style='color:rgba(255,255,255,0.5); margin-top:0.5rem'>
                Upload data and click <b style='color:#a78bfa'>🚀 Run Full Analysis</b> in the sidebar
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        analysis = st.session_state.analysis

        agent_sections = [
            ("🧠", "Customer Insights Report", "customer_insights", "#4f46e5"),
            ("📈", "Market Research Summary", "market_insights", "#7c3aed"),
            ("🏆", "Competitor Analysis", "competitor_analysis", "#db2777"),
            ("🔷", "SWOT Analysis", "swot_analysis", "#0891b2"),
            ("⚡", "Feature Prioritization", "feature_priorities", "#d97706"),
            ("🎯", "Strategic Recommendations", "strategy_recommendations", "#059669"),
            ("📋", "Executive Summary", "executive_summary", "#dc2626"),
        ]

        st.markdown("""
        <div class='glass-card' style='background:linear-gradient(135deg, rgba(79,70,229,0.15), rgba(124,58,237,0.15));
             border:1px solid rgba(79,70,229,0.3); margin-bottom:1.5rem'>
            <div style='display:flex; align-items:center; gap:0.8rem'>
                <div style='font-size:1.5rem'>✅</div>
                <div>
                    <div style='color:white; font-weight:700; font-size:1.05rem'>Analysis Complete</div>
                    <div style='color:rgba(255,255,255,0.5); font-size:0.82rem'>
                        7 agents have completed their analysis. Expand each section to review insights.
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        for icon, title, key, color in agent_sections:
            content = analysis.get(key, "")
            with st.expander(f"{icon} {title}", expanded=(key == "executive_summary")):
                st.markdown(f"""
                <div style='border-left:4px solid {color}; padding:0 0 0 1rem; margin-bottom:0.8rem'>
                    <span style='color:{color}; font-size:0.75rem; font-weight:700; text-transform:uppercase;
                         letter-spacing:0.08em'>AI Analysis · GPT-4o Mini</span>
                </div>
                """, unsafe_allow_html=True)
                if content:
                    st.markdown(content)
                else:
                    st.info("Analysis not available.")


# ═══════════════════════════ TAB 4: CHAT ═════════════════════════════════════
with tab_chat:
    st.markdown("""
    <div class='section-header'>
        <span class='section-title'>Chat with Your Data</span>
        <div class='section-line'></div>
    </div>
    """, unsafe_allow_html=True)

    if not get_vs().is_ready:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:3rem'>
            <div style='font-size:3rem'>💬</div>
            <div style='color:white; font-size:1.2rem; font-weight:600; margin-top:1rem'>
                Load Data First
            </div>
            <div style='color:rgba(255,255,255,0.5); margin-top:0.5rem'>
                Upload and process files to enable conversational analysis
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Suggested questions ──────────────────────────────────────────────
        if not st.session_state.chat_history:
            st.markdown("<div style='color:rgba(255,255,255,0.5); font-size:0.85rem; margin-bottom:0.8rem'>💡 Suggested questions</div>", unsafe_allow_html=True)
            suggestions = [
                "What are the top 3 products by profit margin?",
                "Which region has the highest sales volume?",
                "What do customers complain about most?",
                "What feature improvements are most requested?",
            ]
            sq_cols = st.columns(2)
            for i, q in enumerate(suggestions):
                with sq_cols[i % 2]:
                    if st.button(q, key=f"sug_{i}", use_container_width=True):
                        st.session_state._pending_question = q
                        st.rerun()

        # Handle pending question from suggestion button
        if hasattr(st.session_state, "_pending_question"):
            pending = st.session_state._pending_question
            del st.session_state._pending_question
            st.session_state.chat_history.append({"role": "user", "content": pending})
            with st.spinner("Analyzing..."):
                reply = get_workflow().chat(pending, st.session_state.chat_history)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()

        # ── Message display ──────────────────────────────────────────────────
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f"""
                    <div class='chat-user'><b>You</b><br>{msg['content']}</div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='chat-assistant'>
                        <span style='color:#a78bfa; font-size:0.75rem; font-weight:700'>🤖 Strategy AI</span><br>
                        {msg['content']}
                    </div>
                    """, unsafe_allow_html=True)

        # ── Input ────────────────────────────────────────────────────────────
        with st.form("chat_form", clear_on_submit=True):
            user_input = st.text_input(
                "Ask anything about your data...",
                placeholder="e.g. Which products have the best profit margins?",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send →", use_container_width=False)

        if submitted and user_input.strip():
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.spinner("Thinking..."):
                reply = get_workflow().chat(user_input, st.session_state.chat_history)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()


# ═══════════════════════════ TAB 5: REPORT ═══════════════════════════════════
with tab_report:
    if not st.session_state.analysis_done:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:3rem'>
            <div style='font-size:3rem'>📋</div>
            <div style='color:white; font-size:1.2rem; font-weight:600; margin-top:1rem'>
                No Report Generated
            </div>
            <div style='color:rgba(255,255,255,0.5); margin-top:0.5rem'>
                Run the analysis to generate your executive report
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        analysis = st.session_state.analysis

        # ── Download bar ─────────────────────────────────────────────────────
        dl_col, info_col = st.columns([1, 3])
        with dl_col:
            pdf_bytes = generate_pdf_report(analysis, st.session_state.file_names)
            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name="product_strategy_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with info_col:
            st.markdown(f"""
            <div class='glass-card' style='padding:0.8rem 1.2rem'>
                <span style='color:#10b981; font-weight:600'>✅ Report Ready</span>
                <span style='color:rgba(255,255,255,0.5); font-size:0.82rem; margin-left:1rem'>
                    Data sources: {', '.join(st.session_state.file_names)} · 7 sections · Full analysis
                </span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Executive Summary Card ────────────────────────────────────────────
        st.markdown("""
        <div class='section-header'>
            <span class='section-title'>📋 Executive Summary</span>
            <div class='section-line'></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div class='glass-card' style='border-left:4px solid #dc2626'>
            {analysis.get('executive_summary', '').replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)

        # ── Table of Contents ─────────────────────────────────────────────────
        st.markdown("""
        <div class='section-header' style='margin-top:1.5rem'>
            <span class='section-title'>📑 Full Report Sections</span>
            <div class='section-line'></div>
        </div>
        """, unsafe_allow_html=True)

        report_sections = [
            ("🧠", "1. Customer Insights Report", "customer_insights", "#4f46e5"),
            ("📈", "2. Market Research Summary", "market_insights", "#7c3aed"),
            ("🏆", "3. Competitor Analysis", "competitor_analysis", "#db2777"),
            ("🔷", "4. SWOT Analysis", "swot_analysis", "#0891b2"),
            ("⚡", "5. Feature Prioritization", "feature_priorities", "#d97706"),
            ("🎯", "6. Strategic Recommendations", "strategy_recommendations", "#059669"),
        ]

        for icon, title, key, color in report_sections:
            content = analysis.get(key, "")
            with st.expander(f"{icon} {title}"):
                if content:
                    st.markdown(content)
                else:
                    st.info("Section not available.")
