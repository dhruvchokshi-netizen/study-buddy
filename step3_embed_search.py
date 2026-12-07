from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()

# --- Load and chunk (same as Step 2) ---
pages = PyPDFLoader("data/attention.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pages)
print(f"Chunks ready: {len(chunks)}")

# --- Create the embedding model ---
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

# --- Peek at what an embedding looks like ---
vector = embeddings.embed_query("What is multi-head attention?")
print(f"\nVector length: {len(vector)}")
print(f"First 5 numbers: {vector[:5]}")

# --- Build the vector store (embeds every chunk and stores it) ---
vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
print("\nVector store built!")

# --- Search by meaning ---
query = "What is multi-head attention?"
results = vector_store.similarity_search(query, k=3)

print(f"\nTop 3 chunks for: '{query}'")
for i, doc in enumerate(results, start=1):
    print(f"\n--- Result {i} (page {doc.metadata['page_label']}) ---")
    print(doc.page_content[:400])