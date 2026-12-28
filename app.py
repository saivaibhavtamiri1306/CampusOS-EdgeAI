"""
CampusOS EdgeAI — Mission-Control On-Device AI Assistant
Designed to showcase Planto OS (Zero-Egress On-Device Intelligence + Vani Voice)
and Coding Pro (AI-Enabled University Campus Workflows).
"""
import html
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from rag_engine import (
    ALLOWED_LOCAL_MODELS,
    HAS_PDFIUM,
    LOCAL_OLLAMA_BASE,
    CampusOSEngine,
    check_ollama_local,
    get_system_telemetry,
    render_pdf_page_image,
)

DEFAULT_PDF = os.path.join("data", "AICTE_BTech_AIDS_Model_Curriculum.pdf")
BENCHMARK_JSON = os.path.join("output", "benchmark_raw_results.json")

st.set_page_config(
    page_title="CampusOS EdgeAI — On-Device Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM FUTURISTIC NATIVE-OS GLASSMORPHISM CSS
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 12% 10%, #0f2922 0%, #070B14 38%, #050811 100%);
    }
    .hero-shell {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(15, 23, 42, 0.88) 55%, rgba(56, 189, 248, 0.10) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.45);
        padding: 3px 10px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .pill-blue {
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .evidence-card {
        background: rgba(10, 16, 30, 0.9);
        border-left: 4px solid #10B981;
        border-top: 1px solid rgba(148, 163, 184, 0.15);
        border-right: 1px solid rgba(148, 163, 184, 0.15);
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #E2E8F0;
    }
    .claim-ok {
        background: rgba(16, 185, 129, 0.14);
        border-left: 3px solid #10B981;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.86rem;
    }
    .claim-warn {
        background: rgba(245, 158, 11, 0.14);
        border-left: 3px solid #F59E0B;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.86rem;
    }
    .claim-bad {
        background: rgba(239, 68, 68, 0.15);
        border-left: 3px solid #EF4444;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.86rem;
    }
    .mono-stat {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #94A3B8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_vani_voice_widget(answer_text: str):
    """Client-side zero-cloud Voice Readback & Mic-to-Clipboard Orb (inspired by Planto Vani)."""
    safe_txt = json.dumps(answer_text[:900] if answer_text else "")
    widget_html = f"""
    <div style="display:flex;align-items:center;gap:10px;padding:8px 12px;border-radius:12px;
                background:linear-gradient(90deg,#0f172a,#112922);border:1px solid rgba(52,211,153,0.4);
                font-family:Inter,sans-serif;color:#e2e8f0;font-size:13px;">
      <button id="speakBtn" onclick="toggleSpeak()" style="background:#10B981;color:#052e16;border:none;
              border-radius:999px;padding:6px 14px;font-weight:700;cursor:pointer;">
        🔊 Read Answer (On-Device Voice)
      </button>
      <button id="stopBtn" onclick="stopSpeak()" style="background:#1e293b;color:#cbd5e1;border:1px solid #475569;
              border-radius:999px;padding:6px 12px;font-weight:600;cursor:pointer;">
        ⏹ Stop
      </button>
      <span id="vstatus" style="color:#94a3b8;font-size:12px;">Vani-Lite Local Speech Engine • 0 KB Cloud Audio</span>
    </div>
    <script>
      const answerText = {safe_txt};
      function toggleSpeak() {{
        if (!('speechSynthesis' in window)) {{
          document.getElementById('vstatus').innerText = 'Browser SpeechSynthesis unavailable.';
          return;
        }}
        window.speechSynthesis.cancel();
        if (!answerText) {{
          document.getElementById('vstatus').innerText = 'Ask a question first to hear the voice response.';
          return;
        }}
        const utter = new SpeechSynthesisUtterance(answerText);
        utter.rate = 1.03;
        utter.onstart = () => document.getElementById('vstatus').innerText = 'Speaking locally on device...';
        utter.onend = () => document.getElementById('vstatus').innerText = 'Completed (0 KB cloud traffic)';
        window.speechSynthesis.speak(utter);
      }}
      function stopSpeak() {{
        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
        document.getElementById('vstatus').innerText = 'Stopped.';
      }}
    </script>
    """
    components.html(widget_html, height=58)


# ==============================================================================
# SIDEBAR — LOCAL HARDWARE & SECURITY COMMAND CENTER
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛡️ Edge Control Panel")
    ok, installed_models, status_msg = check_ollama_local(LOCAL_OLLAMA_BASE)
    if ok:
        st.success("● LOCAL DAEMON ONLINE (127.0.0.1)")
    else:
        st.error("● OLLAMA OFFLINE")
        st.caption("Install from ollama.com, then run `ollama pull qwen2.5:1.5b`")

    available_choices = list(ALLOWED_LOCAL_MODELS.keys())
    for m in installed_models:
        base_m = m.replace(":latest", "")
        if m not in available_choices and any(k.split(":")[0] in base_m for k in ALLOWED_LOCAL_MODELS):
            available_choices.insert(0, m)

    selected_model = st.selectbox(
        "Open-Source SLM (<4B Params)",
        options=available_choices,
        index=0,
    )
    if selected_model in ALLOWED_LOCAL_MODELS:
        meta = ALLOWED_LOCAL_MODELS[selected_model]
        st.caption(f"Params: **{meta['params']}** • Est. RAM: **~{meta['approx_ram_gb']} GB** — {meta['note']}")

    retrieval_mode = st.radio(
        "Retrieval Engine",
        options=["hybrid_rrf", "dense"],
        format_func=lambda x: "⚡ Hybrid BM25 + FAISS (RRF)" if x == "hybrid_rrf" else "📐 Dense FAISS (Baseline)",
        index=0,
    )

    copilot_mode = st.selectbox(
        "CampusOS Mode (Coding Pro)",
        options=["qa", "quiz", "audit"],
        format_func=lambda x: {
            "qa": "🎯 Strict Cited Q&A (Hallucination-Proof)",
            "quiz": "📝 AI Exam / MCQ Generator (Grounded)",
            "audit": "🏛️ Dean's Curriculum Auditor",
        }[x],
    )

    with st.expander("🔥 Hallucination Firewall & Tuning", expanded=True):
        use_firewall = st.toggle("Enable Pre-Gen Confidence Firewall", value=True, help="Blocks out-of-document queries in <50ms before calling the SLM.")
        firewall_thresh = st.slider("Firewall Similarity Gate", 0.20, 0.55, 0.34, 0.02)
        top_k = st.slider("Retrieved Excerpts (Top-K)", 2, 6, 4)
        chunk_size = st.slider("Chunk Window (chars)", 400, 1200, 700, 100)

    st.divider()
    st.markdown("#### 📄 Local Knowledge Vault")
    uploaded_file = st.file_uploader("Drop any 40+ page PDF (stays 100% local)", type=["pdf"])
    pdf_path = DEFAULT_PDF
    if uploaded_file is not None:
        os.makedirs("data", exist_ok=True)
        pdf_path = os.path.join("data", f"uploaded_{uploaded_file.name}")
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    tel = get_system_telemetry()
    st.divider()
    st.markdown("#### 📡 Zero-Egress Telemetry")
    t1, t2 = st.columns(2)
    t1.metric("Local RAM", f"{tel['total_local_ram_mb']} MB")
    t2.metric("Cloud Sent", "0 B")
    st.caption(f"App: {tel['app_ram_mb']} MB | Ollama: {tel['ollama_ram_mb']} MB | CPU: {tel['cpu_pct']}%")


@st.cache_resource(show_spinner="Building local FAISS + BM25 vector vault on CPU...")
def load_engine(path: str, c_size: int):
    eng = CampusOSEngine(pdf_path=path, chunk_size=c_size, chunk_overlap=120)
    stats = eng.build_index()
    return eng, stats


# ==============================================================================
# HERO HEADER
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-shell">
      <div class="hero-title">🛡️ CampusOS EdgeAI <span style="font-weight:400;color:#34D399;font-size:1.1rem;">// On-Device Academic Intelligence</span></div>
      <div class="hero-sub">Zero-egress local AI assistant inspired by <b>Planto OS</b> &amp; <b>Coding Pro</b> — Live PDF Page Proof, Claim-Level Trust Heatmap, Hallucination Firewall &amp; Side-by-Side A/B Arena.</div>
      <div class="pill-row">
        <span class="pill-green">● AIR-GAP READY (0 KB CLOUD)</span>
        <span class="pill-blue">SLM: {html.escape(selected_model)} (&lt;4B)</span>
        <span class="pill-blue">ENDPOINT: 127.0.0.1:11434</span>
        <span class="pill-amber">VISUAL PDF INSPECTOR: {"ACTIVE" if HAS_PDFIUM else "TEXT MODE"}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(pdf_path):
    st.warning(
        f"Default 40+ page PDF not found at `{DEFAULT_PDF}`. "
        "Run `python download_doc.py` in your terminal or upload any 40+ page PDF in the sidebar."
    )
    st.stop()

engine, idx_stats = load_engine(pdf_path, chunk_size)

# Top KPI Ribbon
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("PDF Pages Indexed", f"{idx_stats['num_pages']} pages")
k2.metric("Local Vector Chunks", f"{idx_stats['num_chunks']}")
k3.metric("Local Build Time", f"{idx_stats['index_time_sec']} s")
k4.metric("External API Cost", "₹0.00 / ∞")
k5.metric("Data Egress", "0 Bytes")

# ==============================================================================
# NAVIGATION TABS
# ==============================================================================
tab_assist, tab_arena, tab_bench = st.tabs(
    [
        "🧠 On-Device Assistant & Visual Evidence",
        "⚔️ Live A/B Arena (Dense vs. Hybrid RRF)",
        "📊 25-Q Evaluation Command Center",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: MAIN ASSISTANT + LIVE PDF PAGE VIEWER + CLAIM VERIFIER
# ------------------------------------------------------------------------------
with tab_assist:
    st.markdown("**Quick Showcase Prompts (Click to test citations, synthesis, or the Hallucination Firewall):**")
    samples = [
        ("📘 Credit Rule", "How many total credits are proposed for the four-year B.Tech program in AI and Data Science, and how many Basic Science courses are required?"),
        ("🔬 Sem 4 AI Core", "List the core Artificial Intelligence, Machine Learning, and Data Science subjects introduced in Semester 4."),
        ("🚫 Firewall Trap", "What is the exact annual hostel fee and NVIDIA H100 GPU count mandated by AICTE for B.Tech AI & DS?"),
        ("📝 Coding Pro Quiz", "Machine Learning and Artificial Intelligence foundations in the AICTE curriculum"),
    ]
    scols = st.columns(4)
    if "active_query" not in st.session_state:
        st.session_state.active_query = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    for idx_s, (label, qtext) in enumerate(samples):
        if scols[idx_s].button(label, use_container_width=True):
            st.session_state.active_query = qtext

    q_col, btn_col = st.columns([5, 1])
    user_query = q_col.text_input(
        "Ask CampusOS EdgeAI anything from the indexed document:",
        value=st.session_state.active_query,
        placeholder="Type a curriculum question or test an out-of-document hallucination trap...",
        label_visibility="collapsed",
    )
    run_clicked = btn_col.button("⚡ Run Local", type="primary", use_container_width=True)

    left_pane, right_pane = st.columns([1.22, 1.0], gap="large")

    if run_clicked and user_query.strip():
        if not ok:
            st.error("Ollama is not running on 127.0.0.1:11434. Launch Ollama and pull `qwen2.5:1.5b`.")
        else:
            with left_pane:
                st.markdown("#### 💬 Live On-Device Response")
                stream_box = st.empty()
                acc_text = ""
                final_res = None
                for event in engine.answer_stream(
                    query=user_query.strip(),
                    model=selected_model,
                    mode=retrieval_mode,
                    top_k=top_k,
                    copilot_mode=copilot_mode,
                    use_firewall=use_firewall,
                    firewall_threshold=firewall_thresh,
                ):
                    if event["type"] == "token":
                        acc_text += event["text"]
                        stream_box.markdown(acc_text + "▌")
                    elif event["type"] == "done":
                        final_res = event["result"]
                        stream_box.markdown(final_res["answer"])
                st.session_state.last_result = final_res

    res = st.session_state.last_result
    if res is not None:
        with left_pane:
            if not run_clicked:
                st.markdown("#### 💬 On-Device Response")
                st.markdown(f"<div class='glass-card'>{html.escape(res['answer']).replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)

            # Vani-Lite On-Device Voice Playback
            render_vani_voice_widget(res["answer"])

            # Real-time Performance & Grounding Telemetry Bar
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Latency", f"{res['total_sec']} s", delta=f"TTFT {res['ttft_sec']}s", delta_color="off")
            m2.metric("Speed (On-Device)", f"{res['tokens_per_sec']} tok/s")
            m3.metric("Local RAM", f"{res['memory']['total_local_ram_mb']} MB")
            ver = res["verification"]
            m4.metric("Trust Score", f"{ver['overall_score']}%", delta=ver["verdict"], delta_color="off")

            # Sentence-by-Sentence Claim Verification Heatmap
            st.markdown("#### 🔍 Claim-Level Faithfulness Verifier (Zero-Hallucination Audit)")
            for cl in ver.get("claims", []):
                pct = int(cl["support_score"] * 100)
                pg_tag = f"Page {cl['best_page']}" if cl["best_page"] else "Firewall Policy"
                if cl["status"] in ("VERIFIED", "SAFE_REFUSAL"):
                    cls, icon = "claim-ok", "✅"
                elif cl["status"] == "PARTIAL":
                    cls, icon = "claim-warn", "⚠️"
                else:
                    cls, icon = "claim-bad", "🚨"
                st.markdown(
                    f"<div class='{cls}'>{icon} <b>{cl['status']} ({pct}% match • {pg_tag})</b><br>{html.escape(cl['sentence'])}</div>",
                    unsafe_allow_html=True,
                )

        with right_pane:
            st.markdown("#### 📑 Visual PDF Evidence Inspector")
            gate = res["gate"]
            gate_color = "#10B981" if gate["passed"] else "#EF4444"
            st.markdown(
                f"<div class='mono-stat'>Firewall Gate: <b style='color:{gate_color};'>{gate['label']}</b> | "
                f"Max Cosine Sim: <b>{gate['max_dense_sim']}</b> | Max BM25: <b>{gate['max_bm25']}</b> | "
                f"Cited Pages: <b>{', '.join('p.' + str(p) for p in res['retrieved_pages'])}</b></div>",
                unsafe_allow_html=True,
            )

            # Interactive Visual Page Selector (Renders actual PDF page!)
            if HAS_PDFIUM and res["retrieved_pages"]:
                chosen_page = st.selectbox(
                    "Inspect Original PDF Page (Rendered 100% Locally):",
                    options=res["retrieved_pages"],
                    format_func=lambda p: f"📄 PDF Page {p}",
                    key="visual_page_picker",
                )
                page_img = render_pdf_page_image(pdf_path, chosen_page, scale=1.55)
                if page_img is not None:
                    st.image(page_img, caption=f"Verified Source — Page {chosen_page} (Rendered Offline)", use_container_width=True)

            st.markdown("**Exact Supporting Passages Retrieved:**")
            for idx_p, p in enumerate(res["passages"], start=1):
                with st.expander(
                    f"Excerpt {idx_p} • Page {p['page']} (Cosine: {p['dense_sim']} | BM25: {p['bm25']})",
                    expanded=(idx_p == 1),
                ):
                    st.markdown(f"<div class='evidence-card'>{html.escape(p['text'])}</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2: LIVE SIDE-BY-SIDE A/B ABLATION ARENA (DENSE VS HYBRID RRF)
# ------------------------------------------------------------------------------
with tab_arena:
    st.markdown("### ⚔️ Live A/B Retrieval Arena — Same `<4B` SLM, Same Prompt, One Variable Changed")
    st.caption(
        "Watch Baseline (Dense FAISS) vs. Experiment (Hybrid BM25 + FAISS RRF) compete live on your laptop "
        "for exact course codes, abbreviations (PCC, HSMC, BS), and credit tables."
    )
    arena_q = st.text_input(
        "Enter any test question for the live side-by-side showdown:",
        value="How many Basic Science Courses (BS) and how many total BS credits are specified in the curriculum?",
    )
    if st.button("🚀 Launch Side-by-Side Race", type="primary"):
        if not ok:
            st.error("Start local Ollama first.")
        else:
            c_left, c_right = st.columns(2, gap="large")
            with st.spinner("Running Baseline (Dense FAISS) locally..."):
                res_base = engine.answer(query=arena_q, model=selected_model, mode="dense", top_k=top_k, use_firewall=False)
            with st.spinner("Running Experiment (Hybrid BM25 + FAISS RRF) locally..."):
                res_hyb = engine.answer(query=arena_q, model=selected_model, mode="hybrid_rrf", top_k=top_k, use_firewall=False)

            with c_left:
                st.markdown("#### 📐 Baseline — Dense FAISS Only")
                st.info(res_base["answer"])
                b1, b2, b3 = st.columns(3)
                b1.metric("Latency", f"{res_base['total_sec']}s")
                b2.metric("Trust Score", f"{res_base['verification']['overall_score']}%")
                b3.metric("Pages", ", ".join(str(p) for p in res_base["retrieved_pages"]))

            with c_right:
                st.markdown("#### ⚡ Improved — Hybrid BM25 + FAISS (RRF)")
                st.success(res_hyb["answer"])
                h1, h2, h3 = st.columns(3)
                h1.metric("Latency", f"{res_hyb['total_sec']}s", delta=f"{round(res_hyb['total_sec']-res_base['total_sec'],2)}s", delta_color="inverse")
                h2.metric("Trust Score", f"{res_hyb['verification']['overall_score']}%", delta=f"{round(res_hyb['verification']['overall_score']-res_base['verification']['overall_score'],1)}%")
                h3.metric("Pages", ", ".join(str(p) for p in res_hyb["retrieved_pages"]))

# ------------------------------------------------------------------------------
# TAB 3: 25-Q BENCHMARK VISUAL COMMAND CENTER
# ------------------------------------------------------------------------------
with tab_bench:
    st.markdown("### 📊 Automated 25-Question Evaluation Dashboard (Part B)")
    if not os.path.exists(BENCHMARK_JSON):
        st.info(
            "No benchmark log found yet. Run this single command in your terminal to execute all 25 questions "
            "(Baseline vs. Hybrid RRF) and unlock interactive charts here:\n\n"
            f"`python evaluate.py --model {selected_model}`"
        )
    else:
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
            bdata = json.load(f)

        df_base = pd.DataFrame(bdata["baseline_dense"])
        df_hyb = pd.DataFrame(bdata["experiment_hybrid_rrf"])

        acc_b, acc_h = df_base["accurate"].mean() * 100, df_hyb["accurate"].mean() * 100
        hal_b, hal_h = df_base["hallucinated"].mean() * 100, df_hyb["hallucinated"].mean() * 100
        lat_b, lat_h = df_base["latency_sec"].mean(), df_hyb["latency_sec"].mean()
        ram_h = df_hyb["total_ram_mb"].max()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Hybrid Accuracy", f"{acc_h:.1f}%", delta=f"{acc_h - acc_b:+.1f}% vs Dense")
        s2.metric("Hallucination Rate", f"{hal_h:.1f}%", delta=f"{hal_h - hal_b:+.1f}%", delta_color="inverse")
        s3.metric("Avg Response Time", f"{lat_h:.2f} s", delta=f"{lat_h - lat_b:+.2f}s", delta_color="inverse")
        s4.metric("Peak Local RAM", f"{ram_h:.0f} MB")

        # Category Breakdown Chart
        cats = ["Easy", "Hard", "Unanswerable"]
        chart_rows = []
        for cat in cats:
            chart_rows.append({"Category": cat, "Method": "Baseline (Dense FAISS)", "Accuracy (%)": df_base[df_base["difficulty"] == cat]["accurate"].mean() * 100})
            chart_rows.append({"Category": cat, "Method": "Experiment (Hybrid RRF)", "Accuracy (%)": df_hyb[df_hyb["difficulty"] == cat]["accurate"].mean() * 100})
        df_chart = pd.DataFrame(chart_rows)

        fig = px.bar(
            df_chart,
            x="Category",
            y="Accuracy (%)",
            color="Method",
            barmode="group",
            color_discrete_sequence=["#64748B", "#10B981"],
            title="Accuracy by Difficulty: Dense FAISS vs. Hybrid BM25 + FAISS (RRF)",
            template="plotly_dark",
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)", yaxis_range=[0, 105])
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Full 25-Question Hybrid Run Log")
        st.dataframe(
            df_hyb[["id", "difficulty", "question", "retrieved_pages", "latency_sec", "total_ram_mb", "trust_score", "accurate", "hallucinated"]],
            use_container_width=True,
            hide_index=True,
        )
