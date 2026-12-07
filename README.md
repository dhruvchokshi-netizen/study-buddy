# Study Buddy: Agentic RAG Chatbot

A chatbot that answers questions from your own PDF. It is **agentic**: a LangGraph agent decides whether to search the document or reply directly.

## Features
- Upload any PDF and chat with it (Streamlit UI)
- Agent decides when to search (tool calling), instead of always retrieving
- Answers cite page numbers
- Chat memory within a session

## Tech stack
Python, LangChain, LangGraph, Google Gemini (chat + embeddings), Streamlit

## How it works
PDF → chunks → embeddings → vector store → retriever tool → LangGraph agent loop (agent ⇄ tools) → answer

## Setup
```bash
git clone <your-repo-url>
cd study-buddy
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`) with your Gemini API key from aistudio.google.com:
```
GOOGLE_API_KEY=your_key_here
```

## Run
```bash
streamlit run step7_app.py
```

## Learning steps
The `step1` to `step7` files build the project incrementally:
1. First LLM call
2. Load and chunk a PDF
3. Embeddings and vector search
4. Simple RAG chain
5. LangGraph agent
6. Chat memory (terminal)
7. Streamlit web app