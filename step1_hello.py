from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Read the .env file so the API key becomes available to our program
load_dotenv()

# 2. Create the LLM object (our "brain")
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",   # updated model name
)

# 3. Send a message and get the reply
response = llm.invoke("Explain what RAG is in 2 simple sentences.")

# 4. Print only the text part of the reply
print(response.content)