"""
app.py — Streamlit UI for the Multi-Agent Proposal Generation System.

ChatGPT-style interface with:
  - Sidebar: thread management (create, switch, delete)
  - Main area: chat history, transcript upload, user input, DOCX download
  - Persistent conversations via SQLite
"""

import os
import streamlit as st

from workflow import (
    init_db,
    create_thread,
    list_threads,
    update_thread_title,
    delete_thread,
    load_messages,
    save_message,
    load_proposal_state,
    save_full_state,
    run_workflow,
    empty_state,
)
from rag import ensure_index_ready

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Proposal Generator",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for ChatGPT-style UI
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e2e8f0 !important;
    }

    section[data-testid="stSidebar"] .stMarkdown hr {
        border-color: rgba(255,255,255,0.1);
    }

    /* Thread buttons in sidebar */
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255,255,255,0.05) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        width: 100% !important;
        text-align: left !important;
        transition: all 0.2s ease !important;
        font-size: 0.85rem !important;
    }

    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(99, 102, 241, 0.2) !important;
        border-color: rgba(99, 102, 241, 0.4) !important;
        transform: translateX(2px);
    }

    /* Main area */
    .main .block-container {
        max-width: 900px;
        padding-top: 2rem;
    }

    /* Chat messages */
    .chat-msg-user {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        padding: 14px 20px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 2px 12px rgba(99, 102, 241, 0.25);
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .chat-msg-assistant {
        background: rgba(30, 30, 60, 0.6);
        border: 1px solid rgba(255,255,255,0.08);
        color: #e2e8f0;
        padding: 14px 20px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        box-shadow: 0 2px 12px rgba(0,0,0,0.15);
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .chat-msg-assistant code {
        background: rgba(255,255,255,0.1);
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.85em;
    }

    .chat-msg-assistant pre {
        background: rgba(0,0,0,0.3) !important;
        border-radius: 8px;
        padding: 12px;
        overflow-x: auto;
    }

    /* Title area */
    .app-title {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }

    .app-title h1 {
        background: linear-gradient(135deg, #6366f1, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }

    .app-title p {
        color: #94a3b8;
        font-size: 0.9rem;
    }

    /* Upload area */
    .stFileUploader {
        border: 2px dashed rgba(99, 102, 241, 0.3) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        transition: all 0.3s ease;
    }

    .stFileUploader:hover {
        border-color: rgba(99, 102, 241, 0.6) !important;
        background: rgba(99, 102, 241, 0.05);
    }

    /* Input box */
    .stChatInput > div {
        border-radius: 12px !important;
        border: 1px solid rgba(99, 102, 241, 0.3) !important;
    }

    .stChatInput > div:focus-within {
        border-color: rgba(99, 102, 241, 0.6) !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.15) !important;
    }

    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #10b981, #059669) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }

    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #34d399, #10b981) !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
    }

    /* Spinner */
    .stSpinner > div {
        border-color: #6366f1 !important;
    }

    /* Empty state */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: #64748b;
    }

    .empty-state h3 {
        color: #94a3b8;
        margin-bottom: 1rem;
    }

    .empty-state .emoji {
        font-size: 3rem;
        margin-bottom: 1rem;
    }

    /* Delete button */
    .delete-btn > button {
        background: rgba(239, 68, 68, 0.1) !important;
        color: #f87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.2) !important;
        font-size: 0.75rem !important;
        padding: 4px 10px !important;
        border-radius: 6px !important;
    }

    .delete-btn > button:hover {
        background: rgba(239, 68, 68, 0.2) !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

@st.cache_resource
def startup():
    """Run once: init DB and FAISS index."""
    init_db()
    index_ok = ensure_index_ready()
    return index_ok


index_ok = startup()

if not index_ok:
    st.error("⚠️ Could not build FAISS index. Make sure proposal files exist in the `data/` directory.")


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

if "active_thread_id" not in st.session_state:
    st.session_state.active_thread_id = None

if "just_created" not in st.session_state:
    st.session_state.just_created = False


# ---------------------------------------------------------------------------
# Sidebar — Thread Management
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <span style="font-size: 1.8rem;">📄</span>
        <h2 style="margin: 0.3rem 0 0.1rem 0; font-size: 1.2rem; font-weight: 700; 
                    background: linear-gradient(135deg, #a78bfa, #c084fc);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            Proposal Generator
        </h2>
        <p style="font-size: 0.7rem; color: #64748b; margin: 0;">Multi-Agent AI System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # New Thread button
    if st.button("➕  New Thread", key="new_thread", use_container_width=True):
        tid = create_thread("New Thread")
        st.session_state.active_thread_id = tid
        st.session_state.just_created = True
        st.rerun()

    st.markdown("---")
    st.markdown("##### 💬 Conversations")

    threads = list_threads()

    if not threads:
        st.markdown(
            '<p style="color: #64748b; font-size: 0.8rem; text-align: center; padding: 1rem 0;">'
            'No threads yet.<br>Click <b>New Thread</b> to start.</p>',
            unsafe_allow_html=True,
        )
    else:
        for t in threads:
            tid = t["id"]
            is_active = tid == st.session_state.active_thread_id

            col1, col2 = st.columns([5, 1])

            with col1:
                label = t["title"]
                if len(label) > 28:
                    label = label[:28] + "…"
                if is_active:
                    label = f"● {label}"

                if st.button(label, key=f"thread_{tid}", use_container_width=True):
                    st.session_state.active_thread_id = tid
                    st.rerun()

            with col2:
                if st.button("🗑", key=f"del_{tid}"):
                    delete_thread(tid)
                    if st.session_state.active_thread_id == tid:
                        st.session_state.active_thread_id = None
                    st.rerun()

    st.markdown("---")
    st.markdown(
        '<p style="text-align:center; font-size: 0.65rem; color: #475569; padding: 0.5rem 0;">'
        'Powered by LangGraph · Groq · FAISS</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------

# Title
st.markdown("""
<div class="app-title">
    <h1>📄 AI Proposal Generator</h1>
    <p>Upload a discovery call transcript → Get a professional consulting proposal</p>
</div>
""", unsafe_allow_html=True)

# Guard: no thread selected
if st.session_state.active_thread_id is None:
    st.markdown("""
    <div class="empty-state">
        <div class="emoji">💬</div>
        <h3>Welcome to the Proposal Generator</h3>
        <p>Create a <b>New Thread</b> from the sidebar to get started.<br>
        Upload a transcript, ask questions, request revisions — all in one place.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ---------------------------------------------------------------------------
# Active thread
# ---------------------------------------------------------------------------
thread_id = st.session_state.active_thread_id

# Load state from DB
current_state = load_proposal_state(thread_id)
db_messages = current_state["messages"]

# --- Transcript Upload ---
with st.expander("📎 Upload Transcript", expanded=(not db_messages)):
    uploaded = st.file_uploader(
        "Upload a .txt transcript file",
        type=["txt"],
        key=f"upload_{thread_id}",
    )
    if uploaded is not None:
        try:
            transcript_text = uploaded.read().decode("utf-8").strip()
        except Exception:
            st.error("Could not read the uploaded file. Please upload a valid UTF-8 text file.")
            transcript_text = None

        if transcript_text:
            if transcript_text != current_state.get("transcript", ""):
                # Store transcript and run intake
                current_state["transcript"] = transcript_text
                current_state["messages"].append({
                    "role": "user",
                    "content": f"📎 *Transcript uploaded* ({len(transcript_text)} chars)"
                })
                save_message(thread_id, "user", f"📎 *Transcript uploaded* ({len(transcript_text)} chars)")

                # Auto-name the thread
                first_line = transcript_text.split("\n")[0][:60]
                update_thread_title(thread_id, first_line or "Uploaded Transcript")

                with st.spinner("🤖 Agents processing transcript…"):
                    current_state = run_workflow(current_state)

                # Save new assistant messages
                for m in current_state["messages"]:
                    if m["role"] == "assistant" and m not in db_messages:
                        save_message(thread_id, "assistant", m["content"])

                save_full_state(current_state)
                st.rerun()


# --- Chat History ---
messages_to_show = load_messages(thread_id)

if messages_to_show:
    for msg in messages_to_show:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            st.markdown(f'<div class="chat-msg-user">{content}</div>', unsafe_allow_html=True)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(content)


# --- DOCX Download ---
current_state_for_download = load_proposal_state(thread_id)
docx_path = current_state_for_download.get("current_docx_path", "")
if docx_path and os.path.exists(docx_path):
    with open(docx_path, "rb") as f:
        st.download_button(
            label="📥 Download Proposal (DOCX)",
            data=f.read(),
            file_name=os.path.basename(docx_path),
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"download_{thread_id}",
        )

# --- Chat Input ---
user_input = st.chat_input("Ask a question, request a revision, or provide information…", key=f"chat_{thread_id}")

if user_input:
    # Save user message
    save_message(thread_id, "user", user_input)

    # Load fresh state
    state = load_proposal_state(thread_id)
    state["messages"].append({"role": "user", "content": user_input})

    with st.spinner("🤖 Processing…"):
        state = run_workflow(state)

    # Save new assistant messages
    old_msgs = set()
    for m in db_messages:
        old_msgs.add((m["role"], m["content"][:200]))

    for m in state["messages"]:
        key = (m["role"], m["content"][:200])
        if m["role"] == "assistant" and key not in old_msgs:
            save_message(thread_id, "assistant", m["content"])

    save_full_state(state)

    # Auto-name thread from first user message
    threads_list = list_threads()
    for t in threads_list:
        if t["id"] == thread_id and t["title"] == "New Thread":
            title = user_input[:50]
            update_thread_title(thread_id, title)
            break

    st.rerun()
