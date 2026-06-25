"""
workflow.py — LangGraph multi-agent proposal generation workflow.

Six agents:
  1. Supervisor  — intent detection & routing
  2. Intake      — extract structured info from transcript
  3. Research    — FAISS semantic retrieval
  4. Writer      — generate proposal sections
  5. QA          — answer follow-up questions
  6. Revision    — update individual proposal sections

State is persisted to SQLite via the database helpers at the bottom of this
file.  LangGraph orchestrates the agent graph; Groq provides LLM completions.
"""

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

import rag

load_dotenv()

# ---------------------------------------------------------------------------
# Groq client
# ---------------------------------------------------------------------------
from groq import Groq

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"


def _llm(system_prompt: str, user_prompt: str) -> str:
    """Call Groq chat completion and return the assistant content."""
    if not GROQ_API_KEY:
        return "[ERROR] GROQ_API_KEY is not set. Please add it to your .env file."
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=4096,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ProposalState(TypedDict):
    thread_id: str
    transcript: str
    extracted_info: dict
    missing_fields: list
    retrieved_chunks: list
    proposal_sections: dict
    current_docx_path: str
    messages: list          # list of {"role": ..., "content": ...}
    pending_missing_fields: bool
    user_intent: str


def empty_state(thread_id: str | None = None) -> ProposalState:
    return ProposalState(
        thread_id=thread_id or str(uuid.uuid4()),
        transcript="",
        extracted_info={},
        missing_fields=[],
        retrieved_chunks=[],
        proposal_sections={},
        current_docx_path="",
        messages=[],
        pending_missing_fields=False,
        user_intent="",
    )


# ===================================================================
# AGENTS
# ===================================================================

# ---------------------------------------------------------------------------
# 1. Supervisor Agent — intent detection & routing
# ---------------------------------------------------------------------------

def supervisor_agent(state: ProposalState) -> ProposalState:
    """Classify user intent and set the routing flag."""
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    # If there is a pending missing-fields prompt and user replied
    if state.get("pending_missing_fields", False) and last_user_msg:
        state["user_intent"] = "MISSING_INFO_RESPONSE"
        return state

    # Heuristic fast-paths
    lower = last_user_msg.lower()
    if state.get("transcript") and not state.get("extracted_info"):
        state["user_intent"] = "UPLOAD_TRANSCRIPT"
        return state

    # Use LLM for classification when heuristics aren't enough
    system = (
        "You are an intent classifier. Given the user message and conversation context, "
        "classify the intent into EXACTLY one of these categories:\n"
        "- UPLOAD_TRANSCRIPT  (user uploaded or pasted a transcript)\n"
        "- QUESTION           (user asks a question about the transcript, proposal, or client)\n"
        "- REVISION           (user wants to change/update/improve a part of the proposal)\n"
        "- MISSING_INFO_RESPONSE (user is providing previously missing information)\n\n"
        "Reply with ONLY the category name, nothing else."
    )
    context_parts = []
    if state.get("extracted_info"):
        context_parts.append(f"Extracted info exists: {json.dumps(state['extracted_info'], default=str)[:500]}")
    if state.get("proposal_sections"):
        context_parts.append("A proposal has already been generated.")
    context_str = "\n".join(context_parts) if context_parts else "No prior context."

    user = f"Context:\n{context_str}\n\nUser message:\n{last_user_msg}"
    result = _llm(system, user).strip().upper()

    # Normalize
    for intent in ("UPLOAD_TRANSCRIPT", "QUESTION", "REVISION", "MISSING_INFO_RESPONSE"):
        if intent in result:
            state["user_intent"] = intent
            return state

    # Default to QUESTION
    state["user_intent"] = "QUESTION"
    return state


# ---------------------------------------------------------------------------
# 2. Intake Agent — extract structured info from transcript
# ---------------------------------------------------------------------------

def intake_agent(state: ProposalState) -> ProposalState:
    system = (
        "You are a structured information extraction agent.\n"
        "Given a client discovery call transcript, extract the following fields:\n"
        "  company_name, industry, problem, goals, budget, timeline, stakeholders\n\n"
        "Rules:\n"
        "- Only extract what is EXPLICITLY stated. Never guess.\n"
        "- If a field is not mentioned, set it to null.\n"
        "- stakeholders should be a list of names with roles.\n"
        "- Return VALID JSON with the keys above PLUS a \"missing_fields\" array\n"
        "  listing any keys whose value is null.\n\n"
        "Return ONLY the JSON object. No markdown fences, no explanation."
    )
    transcript = state.get("transcript", "")
    raw = _llm(system, transcript)

    # Parse JSON from response
    try:
        # Try to find JSON in the response
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            info = json.loads(json_match.group())
        else:
            info = json.loads(raw)
    except json.JSONDecodeError:
        info = {
            "company_name": None, "industry": None, "problem": None,
            "goals": None, "budget": None, "timeline": None,
            "stakeholders": [], "missing_fields": ["parse_error"],
            "raw_response": raw,
        }

    missing = info.get("missing_fields", [])
    if not missing:
        missing = [k for k in ("company_name", "industry", "problem", "goals", "budget", "timeline")
                   if not info.get(k)]
        info["missing_fields"] = missing

    state["extracted_info"] = info
    state["missing_fields"] = missing
    state["pending_missing_fields"] = len(missing) > 0

    # Build assistant message
    summary = f"**Extracted Information:**\n```json\n{json.dumps(info, indent=2, default=str)}\n```"
    if missing:
        summary += (
            f"\n\n⚠️ **Missing fields detected:** {', '.join(missing)}\n\n"
            "Would you like to:\n"
            "1. **Provide the missing information** (just type the details)\n"
            "2. **Continue anyway** (type \"continue\")"
        )
    state["messages"].append({"role": "assistant", "content": summary})
    return state


# ---------------------------------------------------------------------------
# Helper: handle missing-info response
# ---------------------------------------------------------------------------

def handle_missing_info(state: ProposalState) -> ProposalState:
    """Merge user-provided missing info into extracted_info."""
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    if last_user_msg.strip().lower() in ("continue", "skip", "continue anyway", "2"):
        state["pending_missing_fields"] = False
        state["messages"].append({
            "role": "assistant",
            "content": "Proceeding without the missing fields. Starting research and proposal generation…"
        })
        return state

    # Use LLM to merge new info
    system = (
        "You are a data merge assistant. The user has provided additional information "
        "to fill in missing fields from a client transcript extraction.\n\n"
        "Current extracted info:\n"
        f"{json.dumps(state['extracted_info'], indent=2, default=str)}\n\n"
        "Missing fields: " + ", ".join(state.get("missing_fields", [])) + "\n\n"
        "Given the user's message, update the extracted info JSON with any new values.\n"
        "Return ONLY the complete updated JSON object. No markdown fences."
    )
    raw = _llm(system, last_user_msg)
    try:
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            updated = json.loads(json_match.group())
        else:
            updated = json.loads(raw)
        state["extracted_info"] = updated
        still_missing = [k for k in ("company_name", "industry", "problem", "goals", "budget", "timeline")
                         if not updated.get(k)]
        state["missing_fields"] = still_missing
        updated["missing_fields"] = still_missing
        state["pending_missing_fields"] = len(still_missing) > 0
    except json.JSONDecodeError:
        state["pending_missing_fields"] = False

    if state["pending_missing_fields"]:
        state["messages"].append({
            "role": "assistant",
            "content": (
                f"Updated information recorded. Still missing: {', '.join(state['missing_fields'])}\n\n"
                "Provide these or type **continue** to proceed."
            )
        })
    else:
        state["messages"].append({
            "role": "assistant",
            "content": "All information captured. Starting research and proposal generation…"
        })
    return state


# ---------------------------------------------------------------------------
# 3. Research Agent — semantic retrieval over proposal knowledge base
# ---------------------------------------------------------------------------

def research_agent(state: ProposalState) -> ProposalState:
    info = state.get("extracted_info", {})
    query_parts = []
    if info.get("industry"):
        query_parts.append(str(info["industry"]))
    if info.get("problem"):
        query_parts.append(str(info["problem"]))
    if info.get("goals"):
        query_parts.append(str(info["goals"]))
    query = " ".join(query_parts) if query_parts else "general business consulting proposal"

    try:
        results = rag.search(query, top_k=5)
        state["retrieved_chunks"] = results
    except Exception as e:
        state["retrieved_chunks"] = []
        state["messages"].append({
            "role": "assistant",
            "content": f"⚠️ RAG search encountered an issue: {e}. Continuing without reference proposals."
        })
    return state


# ---------------------------------------------------------------------------
# 4. Writer Agent — generate proposal sections
# ---------------------------------------------------------------------------

def writer_agent(state: ProposalState) -> ProposalState:
    info = state.get("extracted_info", {})
    chunks = state.get("retrieved_chunks", [])

    reference_text = ""
    for i, ch in enumerate(chunks[:5], 1):
        reference_text += f"\n--- Reference {i} (source: {ch['source']}, section: {ch['section']}) ---\n{ch['text']}\n"

    system = (
        "You are a professional proposal writer for a consulting firm.\n"
        "Generate a complete consulting proposal with these EXACT sections:\n"
        "1. cover — Title, client name, date, confidential notice\n"
        "2. executive_summary — Problem overview and proposed approach\n"
        "3. solution — Detailed proposed solution with phases\n"
        "4. timeline — Project timeline with milestones\n"
        "5. budget — Budget breakdown\n"
        "6. next_steps — Actionable next steps\n\n"
        "Rules:\n"
        "- Write professionally but clearly\n"
        "- Use the reference proposals for style and structure inspiration\n"
        "- Base all content on the client's extracted information\n"
        "- Do NOT invent facts not present in the extracted info\n"
        "- If budget/timeline info is missing, suggest reasonable ranges based on similar proposals\n"
        "- Return VALID JSON with keys: cover, executive_summary, solution, timeline, budget, next_steps\n"
        "- Each value should be the full text content of that section\n"
        "- Return ONLY the JSON object. No markdown fences, no explanation."
    )

    user = (
        f"Client Information:\n{json.dumps(info, indent=2, default=str)}\n\n"
        f"Reference Proposals:\n{reference_text}"
    )

    raw = _llm(system, user)
    try:
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            sections = json.loads(json_match.group())
        else:
            sections = json.loads(raw)
    except json.JSONDecodeError:
        sections = {
            "cover": "Proposal",
            "executive_summary": raw[:1000],
            "solution": "See executive summary.",
            "timeline": "To be determined.",
            "budget": "To be determined.",
            "next_steps": "Schedule follow-up meeting.",
        }

    state["proposal_sections"] = sections

    # Build pretty display
    display_parts = ["## 📄 Generated Proposal\n"]
    section_titles = {
        "cover": "Cover",
        "executive_summary": "Executive Summary",
        "solution": "Proposed Solution",
        "timeline": "Timeline",
        "budget": "Budget",
        "next_steps": "Next Steps",
    }
    for key in ("cover", "executive_summary", "solution", "timeline", "budget", "next_steps"):
        title = section_titles.get(key, key.replace("_", " ").title())
        content = sections.get(key, "N/A")
        display_parts.append(f"### {title}\n{content}\n")

    state["messages"].append({"role": "assistant", "content": "\n".join(display_parts)})
    return state


# ---------------------------------------------------------------------------
# 5. QA Agent — answer follow-up questions
# ---------------------------------------------------------------------------

def qa_agent(state: ProposalState) -> ProposalState:
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    system = (
        "You are a Q&A assistant for a consulting engagement.\n"
        "Answer the user's question using ONLY the following context. "
        "Do NOT make up information.\n\n"
        "If the answer is not in the context, say so clearly."
    )

    context_parts = []
    if state.get("transcript"):
        context_parts.append(f"## Transcript\n{state['transcript'][:3000]}")
    if state.get("extracted_info"):
        context_parts.append(f"## Extracted Info\n{json.dumps(state['extracted_info'], indent=2, default=str)}")
    if state.get("proposal_sections"):
        for k, v in state["proposal_sections"].items():
            context_parts.append(f"## Proposal — {k}\n{v}")

    user = f"Context:\n{''.join(context_parts)}\n\nQuestion: {last_user_msg}"
    answer = _llm(system, user)

    state["messages"].append({"role": "assistant", "content": answer})
    return state


# ---------------------------------------------------------------------------
# 6. Revision Agent — update individual proposal sections
# ---------------------------------------------------------------------------

def revision_agent(state: ProposalState) -> ProposalState:
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    current_sections = state.get("proposal_sections", {})
    if not current_sections:
        state["messages"].append({
            "role": "assistant",
            "content": "No proposal has been generated yet. Please upload a transcript first."
        })
        return state

    system = (
        "You are a proposal revision assistant.\n"
        "The user wants to change a specific part of the proposal.\n\n"
        "Current proposal sections:\n"
        f"{json.dumps(current_sections, indent=2, default=str)}\n\n"
        "Instructions:\n"
        "1. Identify which section(s) the user wants to change\n"
        "2. Rewrite ONLY those sections\n"
        "3. Return a JSON object containing ONLY the modified section keys with updated content\n"
        "4. Do NOT include unchanged sections\n"
        "5. Return ONLY the JSON object. No markdown fences, no explanation."
    )

    raw = _llm(system, last_user_msg)
    try:
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            updated = json.loads(json_match.group())
        else:
            updated = json.loads(raw)
    except json.JSONDecodeError:
        state["messages"].append({
            "role": "assistant",
            "content": f"I revised the section as requested:\n\n{raw}"
        })
        return state

    # Merge updates
    for key, value in updated.items():
        current_sections[key] = value
    state["proposal_sections"] = current_sections

    # Display
    changed_keys = list(updated.keys())
    display = f"✅ **Updated section(s):** {', '.join(changed_keys)}\n\n"
    for key in changed_keys:
        display += f"### {key.replace('_', ' ').title()}\n{updated[key]}\n\n"
    display += "_A new DOCX will be generated with the updated proposal._"

    state["messages"].append({"role": "assistant", "content": display})
    return state


# ===================================================================
# DOCX GENERATION
# ===================================================================

def generate_docx(state: ProposalState) -> str:
    """Generate a Word document from proposal_sections. Returns the file path."""
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    sections = state.get("proposal_sections", {})
    if not sections:
        return ""

    doc = Document()

    # Styles
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)

    # Cover
    cover_text = sections.get("cover", "Consulting Proposal")
    doc.add_paragraph("")
    doc.add_paragraph("")
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(cover_text.split("\n")[0] if cover_text else "Consulting Proposal")
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(0, 51, 102)

    if "\n" in cover_text:
        subtitle = doc.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for line in cover_text.split("\n")[1:]:
            if line.strip():
                sub_run = subtitle.add_run(line.strip() + "\n")
                sub_run.font.size = Pt(12)
                sub_run.font.color.rgb = RGBColor(80, 80, 80)

    doc.add_page_break()

    # Sections
    section_titles = {
        "executive_summary": "Executive Summary",
        "solution": "Proposed Solution",
        "timeline": "Timeline",
        "budget": "Budget",
        "next_steps": "Next Steps",
    }

    for key in ("executive_summary", "solution", "timeline", "budget", "next_steps"):
        content = sections.get(key, "")
        if not content:
            continue
        heading = doc.add_heading(section_titles.get(key, key.replace("_", " ").title()), level=1)
        for run in heading.runs:
            run.font.color.rgb = RGBColor(0, 51, 102)

        for para_text in content.split("\n"):
            if para_text.strip():
                p = doc.add_paragraph(para_text.strip())
                p.paragraph_format.space_after = Pt(6)

        doc.add_paragraph("")  # spacer

    # Save
    base_dir = os.path.dirname(os.path.abspath(__file__))
    docs_dir = os.path.join(base_dir, "generated_docs")
    os.makedirs(docs_dir, exist_ok=True)

    thread_id = state.get("thread_id", "unknown")
    filename = f"proposal_{thread_id[:8]}.docx"
    filepath = os.path.join(docs_dir, filename)
    doc.save(filepath)
    return filepath


# ===================================================================
# LANGGRAPH WORKFLOW
# ===================================================================

def _route_after_supervisor(state: ProposalState) -> str:
    """Router function: decide next node based on user_intent."""
    intent = state.get("user_intent", "")
    if intent == "UPLOAD_TRANSCRIPT":
        return "intake"
    elif intent == "QUESTION":
        return "qa"
    elif intent == "REVISION":
        return "revision"
    elif intent == "MISSING_INFO_RESPONSE":
        return "handle_missing_info"
    return "qa"


def _route_after_intake(state: ProposalState) -> str:
    """After intake, either wait for missing info or proceed to research."""
    if state.get("pending_missing_fields"):
        return END
    return "research"


def _route_after_missing_info(state: ProposalState) -> str:
    """After handling missing info, either wait again or proceed."""
    if state.get("pending_missing_fields"):
        return END
    return "research"


def _route_after_revision(state: ProposalState) -> str:
    """After revision, generate new DOCX."""
    return "generate_docx_node"


def _generate_docx_node(state: ProposalState) -> ProposalState:
    """Node wrapper for DOCX generation."""
    path = generate_docx(state)
    if path:
        state["current_docx_path"] = path
        state["messages"].append({
            "role": "assistant",
            "content": f"📥 **DOCX generated:** `{os.path.basename(path)}`\nUse the download button below to save it."
        })
    return state


def build_graph() -> StateGraph:
    """Build the LangGraph agent workflow."""
    graph = StateGraph(ProposalState)

    # Add nodes
    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("intake", intake_agent)
    graph.add_node("research", research_agent)
    graph.add_node("writer", writer_agent)
    graph.add_node("qa", qa_agent)
    graph.add_node("revision", revision_agent)
    graph.add_node("handle_missing_info", handle_missing_info)
    graph.add_node("generate_docx_node", _generate_docx_node)

    # Entry
    graph.set_entry_point("supervisor")

    # Conditional routing from supervisor
    graph.add_conditional_edges("supervisor", _route_after_supervisor, {
        "intake": "intake",
        "qa": "qa",
        "revision": "revision",
        "handle_missing_info": "handle_missing_info",
    })

    # After intake — either wait for user or proceed
    graph.add_conditional_edges("intake", _route_after_intake, {
        END: END,
        "research": "research",
    })

    # After missing info handler
    graph.add_conditional_edges("handle_missing_info", _route_after_missing_info, {
        END: END,
        "research": "research",
    })

    # Linear chain: research → writer → docx → end
    graph.add_edge("research", "writer")
    graph.add_edge("writer", "generate_docx_node")
    graph.add_edge("generate_docx_node", END)

    # QA → end
    graph.add_edge("qa", END)

    # Revision → docx → end
    graph.add_conditional_edges("revision", _route_after_revision, {
        "generate_docx_node": "generate_docx_node",
    })

    return graph


# Compile the graph once
_compiled_graph = None


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        g = build_graph()
        _compiled_graph = g.compile()
    return _compiled_graph


def run_workflow(state: ProposalState) -> ProposalState:
    """Execute the compiled LangGraph workflow with the given state."""
    graph = get_compiled_graph()
    result = graph.invoke(state)
    return result


# ===================================================================
# DATABASE (SQLite persistence)
# ===================================================================

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database.db")


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = _get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS threads (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 'New Thread',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (thread_id) REFERENCES threads(id)
        );

        CREATE TABLE IF NOT EXISTS proposal_state (
            thread_id TEXT PRIMARY KEY,
            transcript TEXT DEFAULT '',
            extracted_info_json TEXT DEFAULT '{}',
            proposal_sections_json TEXT DEFAULT '{}',
            retrieved_chunks_json TEXT DEFAULT '[]',
            missing_fields_json TEXT DEFAULT '[]',
            pending_missing_fields INTEGER DEFAULT 0,
            current_docx_path TEXT DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (thread_id) REFERENCES threads(id)
        );
    """)
    conn.commit()
    conn.close()


# --- Thread CRUD ---

def create_thread(title: str = "New Thread") -> str:
    thread_id = str(uuid.uuid4())
    conn = _get_db()
    conn.execute(
        "INSERT INTO threads (id, title, created_at) VALUES (?, ?, ?)",
        (thread_id, title, datetime.now(timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()
    return thread_id


def list_threads() -> list[dict]:
    conn = _get_db()
    rows = conn.execute(
        "SELECT id, title, created_at FROM threads ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_thread_title(thread_id: str, title: str):
    conn = _get_db()
    conn.execute("UPDATE threads SET title = ? WHERE id = ?", (title, thread_id))
    conn.commit()
    conn.close()


def delete_thread(thread_id: str):
    conn = _get_db()
    conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
    conn.execute("DELETE FROM proposal_state WHERE thread_id = ?", (thread_id,))
    conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
    conn.commit()
    conn.close()


# --- Messages ---

def save_message(thread_id: str, role: str, content: str):
    conn = _get_db()
    conn.execute(
        "INSERT INTO messages (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (thread_id, role, content, datetime.now(timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()


def load_messages(thread_id: str) -> list[dict]:
    conn = _get_db()
    rows = conn.execute(
        "SELECT role, content, timestamp FROM messages WHERE thread_id = ? ORDER BY timestamp ASC",
        (thread_id,)
    ).fetchall()
    conn.close()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


# --- Proposal State ---

def save_proposal_state(state: ProposalState):
    conn = _get_db()
    conn.execute("""
        INSERT INTO proposal_state (
            thread_id, transcript, extracted_info_json,
            proposal_sections_json, retrieved_chunks_json,
            missing_fields_json, pending_missing_fields,
            current_docx_path, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(thread_id) DO UPDATE SET
            transcript = excluded.transcript,
            extracted_info_json = excluded.extracted_info_json,
            proposal_sections_json = excluded.proposal_sections_json,
            retrieved_chunks_json = excluded.retrieved_chunks_json,
            missing_fields_json = excluded.missing_fields_json,
            pending_missing_fields = excluded.pending_missing_fields,
            current_docx_path = excluded.current_docx_path,
            updated_at = excluded.updated_at
    """, (
        state["thread_id"],
        state.get("transcript", ""),
        json.dumps(state.get("extracted_info", {}), default=str),
        json.dumps(state.get("proposal_sections", {}), default=str),
        json.dumps(state.get("retrieved_chunks", []), default=str),
        json.dumps(state.get("missing_fields", []), default=str),
        1 if state.get("pending_missing_fields") else 0,
        state.get("current_docx_path", ""),
        datetime.now(timezone.utc).isoformat(),
    ))
    conn.commit()
    conn.close()


def load_proposal_state(thread_id: str) -> ProposalState:
    """Load full state from DB, including messages."""
    conn = _get_db()
    row = conn.execute(
        "SELECT * FROM proposal_state WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    conn.close()

    messages = load_messages(thread_id)

    if row is None:
        state = empty_state(thread_id)
        state["messages"] = messages
        return state

    return ProposalState(
        thread_id=thread_id,
        transcript=row["transcript"] or "",
        extracted_info=json.loads(row["extracted_info_json"] or "{}"),
        missing_fields=json.loads(row["missing_fields_json"] or "[]"),
        retrieved_chunks=json.loads(row["retrieved_chunks_json"] or "[]"),
        proposal_sections=json.loads(row["proposal_sections_json"] or "{}"),
        current_docx_path=row["current_docx_path"] or "",
        messages=messages,
        pending_missing_fields=bool(row["pending_missing_fields"]),
        user_intent="",
    )


def save_full_state(state: ProposalState):
    """Persist state + any new messages to the database."""
    save_proposal_state(state)
