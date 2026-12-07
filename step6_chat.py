from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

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

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


# ---------- 6. Run it ----------
def to_text(content):
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


config = {"configurable": {"thread_id": "session-1"}}

print("Study Buddy is ready! Type 'quit' to exit.")
while True:
    try:
        question = input("\nYou: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
        break
    if question.lower() in ("quit", "exit"):
        print("Bye!")
        break
    if not question:
        continue

    result = app.invoke({"messages": [("user", question)]}, config=config)

    messages = result["messages"]
    last_user = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    used_search = any(isinstance(m, ToolMessage) for m in messages[last_user:])

    print(f"[searched document: {used_search}]")
    print("Study Buddy:", to_text(messages[-1].content))