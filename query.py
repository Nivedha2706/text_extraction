from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# Load vector database
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 50}
)

# Load LLM
llm = OllamaLLM(model="llama3.2:3b")

# Input question
query = input("Ask a question: ")

# Retrieve relevant documents
docs = retriever.invoke(query)

context = "\n\n".join([doc.page_content for doc in docs])

# Prompt template
template = """
Answer the question based only on the following context:

{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": query
})

print("\nAnswer:")
print(response)