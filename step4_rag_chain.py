from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------- 1. Build the knowledge base (Steps 2 and 3) ----------
pages = PyPDFLoader("data/attention.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pages)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)

# A retriever is a vector store wrapped with ".invoke(question) -> chunks"
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# ---------- 2. The LLM ----------
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# ---------- 3. The prompt ----------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a study assistant. Answer the question using ONLY the context below. "
     "If the answer is not in the context, say \"I couldn't find that in the document.\" "
     "Keep the answer clear and simple.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

# ---------- 4. The chain: prompt -> LLM -> plain text ----------
chain = prompt | llm | StrOutputParser()

# ---------- 5. Put it all together ----------
def ask(question):
    docs = retriever.invoke(question)

    context = "\n\n".join(
        f"[Page {d.metadata['page_label']}]\n{d.page_content}" for d in docs
    )

    answer = chain.invoke({"context": context, "question": question})

    sources = sorted({d.metadata["page_label"] for d in docs})
    return answer, sources


for q in [
    "What are the three ways the Transformer uses multi-head attention?",
    "Who won the 2018 FIFA World Cup?",
]:
    answer, sources = ask(q)
    print("\nQ:", q)
    print("A:", answer)
    print("Sources:", sources)