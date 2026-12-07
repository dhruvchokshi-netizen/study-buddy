from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. LOAD: read the PDF
loader = PyPDFLoader("data/attention.pdf")
pages = loader.load()

print(f"Number of pages loaded: {len(pages)}")
print("--- First page preview ---")
print(pages[0].page_content[:300])
print("--- Metadata of first page ---")
print(pages[0].metadata)

# 2. CHUNK: split pages into small pieces
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(pages)

print(f"\nNumber of chunks created: {len(chunks)}")
print("--- Sample chunk ---")
print(chunks[3].page_content)
print("--- Sample chunk metadata ---")
print(chunks[3].metadata)