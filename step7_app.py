import os
import uuid
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

SYSTEM_PROMPT = (
    "You are Study Buddy, a study assistant that answers ONLY from the document "
    "the user uploaded. "
    "For greetings and small talk, reply directly. "
    "For ANY other question, ALWAYS use the search_document tool first, "
    "even if the question seems unrelated, "
    "then answer using only what it returned, and mention the page numbers. "
    "If the search results don't contain the answer, say you couldn't find it in the document. "
    "Never answer factual questions from your own knowledge."
)


# ---------- Helper functions ----------
def to_text(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def build_retriever(uploaded_file):
    # PyPDFLoader needs a file path, so save the upload to a temporary file first
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    pages = PyPDFLoader(tmp_path).load()
    os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    if not chunks:
        return None  # no readable text (probably a scanned PDF)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 4})


def build_agent(retriever):
    @tool
    def search_document(query: str) -> str:
        """Search the user's uploaded document for information.
        Use this for any question about the document's contents."""
        docs = retriever.invoke(query)
        return "\n\n".join(
            f"[Page {d.metadata['page_label']}]\n{d.page_content}" for d in docs
        )

    tools = [search_document]
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=MemorySaver())


# ---------- Page setup ----------
st.set_page_config(page_title="Study Buddy", page_icon="📚")
st.title("📚 Study Buddy")
st.caption("Upload a PDF and chat with it. The agent decides when to search your document.")

# ---------- Session state (survives re-runs) ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "agent" not in st.session_state:
    st.session_state.agent = None
if "doc_key" not in st.session_state:
    st.session_state.doc_key = None

# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("Your document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# ---------- Build the agent only when a NEW file is uploaded ----------
doc_key = f"{uploaded.name}-{uploaded.size}"
if st.session_state.doc_key != doc_key:
    with st.spinner("Reading and indexing your PDF..."):
        retriever = build_retriever(uploaded)
    if retriever is None:
        st.error("I couldn't find any readable text in this PDF. Is it a scanned image?")
        st.stop()
    st.session_state.agent = build_agent(retriever)
    st.session_state.doc_key = doc_key
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())

st.sidebar.success(f"Loaded: {uploaded.name}")

# ---------- Show the chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("searched") is not None:
            st.caption("🔍 Searched the document" if msg["searched"] else "💬 Replied directly")

# ---------- Handle a new question ----------
question = st.chat_input("Ask something about your document...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = st.session_state.agent.invoke(
                {"messages": [("user", question)]}, config=config
            )
            messages = result["messages"]
            last_user = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            searched = any(isinstance(m, ToolMessage) for m in messages[last_user:])
            answer = to_text(messages[-1].content)

        st.markdown(answer)
        st.caption("🔍 Searched the document" if searched else "💬 Replied directly")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "searched": searched}
    )