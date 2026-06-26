import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, message="`langchain-community` is being sunset.*")

try:
    from langchain.document_loaders import CSVLoader
except Exception:
    from langchain_community.document_loaders import CSVLoader

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except Exception:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Load CSV
loader = CSVLoader(file_path="feedback_100_records.csv")
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# Create embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Store in ChromaDB
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector database created successfully!")