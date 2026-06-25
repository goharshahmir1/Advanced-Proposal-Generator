# 📄 Multi-Agent AI Proposal Generator

A ChatGPT-style application that generates professional consulting proposals from client discovery call transcripts. Built with **LangGraph**, **Streamlit**, **Groq API**, **FAISS**, **SQLite**, and **python-docx**.

## Features

- **Upload a transcript** — paste or upload a client discovery call transcript
- **AI-powered extraction** — automatically extracts structured client information
- **Semantic search (RAG)** — retrieves relevant examples from a knowledge base of past proposals
- **Professional proposal generation** — creates a complete proposal with cover, executive summary, solution, timeline, budget, and next steps
- **DOCX export** — download the proposal as a formatted Word document
- **Follow-up Q&A** — ask questions about the transcript or proposal
- **Targeted revisions** — request changes to specific sections without regenerating the whole proposal
- **Persistent conversations** — conversations survive app restarts via SQLite
- **Multi-thread support** — switch between multiple conversation threads like ChatGPT

## Architecture

Six LangGraph agents orchestrated by a Supervisor:

| Agent | Role |
|-------|------|
| **Supervisor** | Detects intent, routes tasks, manages state |
| **Intake** | Extracts structured info from transcripts |
| **Research** | FAISS semantic retrieval over proposal knowledge base |
| **Writer** | Generates proposal sections from extracted info + examples |
| **QA** | Answers follow-up questions using transcript/proposal context |
| **Revision** | Updates individual proposal sections on request |

## Tech Stack

- Python 3.11+
- LangGraph (agent orchestration)
- Streamlit (UI)
- Groq API with Llama 3.3 70B (LLM)
- FAISS + SentenceTransformers (semantic search)
- SQLite (persistence)
- python-docx (DOCX generation)

## Project Structure

```
project/
├── app.py                  # Streamlit UI
├── workflow.py             # LangGraph agents, state, DB
├── rag.py                  # FAISS indexing and search
├── data/                   # Proposal knowledge base (.txt files)
├── generated_docs/         # Generated DOCX files
├── faiss_index/            # Persisted FAISS index
├── database.db             # SQLite database
├── .env                    # API keys
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free API key at [console.groq.com](https://console.groq.com).

### 3. Run the app

```bash
streamlit run app.py
```

## Usage

1. Click **New Thread** in the sidebar
2. Upload a `.txt` transcript file using the upload area
3. The system extracts client information and highlights missing fields
4. If fields are missing, provide them or type "continue" to proceed
5. The system searches past proposals and generates a new one
6. Download the DOCX using the download button
7. Ask follow-up questions (e.g., "What budget did the client mention?")
8. Request revisions (e.g., "Make the timeline section more detailed")
9. Switch between threads using the sidebar

## Sample Transcript

A sample transcript (`data/client_transcript.txt`) is included for testing.

## Notes

- The FAISS index is built automatically on first run from files in `data/`
- All conversations and proposals persist in `database.db`
- Generated DOCX files are saved in `generated_docs/`
- The app uses the `all-MiniLM-L6-v2` SentenceTransformer model for embeddings (downloaded on first run)
