from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# ---------- 1. Knowledge base (same as before) ----------
pages = PyPDFLoader("data/attention.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pages)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})


# ---------- 2. The tool ----------
@tool
def search_document(query: str) -> str:
    """Search the 'Attention Is All You Need' paper for information.
    Use this for any question about the Transformer, attention, or the paper's contents."""
    docs = retriever.invoke(query)
    return "\n\n".join(
        f"[Page {d.metadata['page_label']}]\n{d.page_content}" for d in docs
    )


# ---------- 3. The LLM, now aware of the tool ----------
tools = [search_document]
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are Study Buddy, a study assistant that answers ONLY from the document "
    "'Attention Is All You Need'. "
    "For greetings and small talk, reply directly. "
    "For ANY other question, ALWAYS use the search_document tool first, "
    "then answer using only what it returned, and mention the page numbers. "
    "If the search results don't contain the answer, say you couldn't find it in the document. "
    "Never answer factual questions from your own knowledge."
)


# ---------- 4. The nodes ----------
def agent_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)


# ---------- 5. Build the graph ----------
graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

app = graph.compile()


# ---------- 6. Run it ----------
def to_text(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def ask(question):
    result = app.invoke({"messages": [("user", question)]})
    used_search = any(isinstance(m, ToolMessage) for m in result["messages"])
    print(f"\nQ: {question}")
    print(f"Searched the document? {used_search}")
    print("A:", to_text(result["messages"][-1].content))


ask("Hello!")
ask("Why does the Transformer use positional encoding?")
ask("Who won the 2018 FIFA World Cup?")