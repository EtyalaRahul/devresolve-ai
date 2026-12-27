import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv(override=True)

# 1. Connect to Pinecone
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index(INDEX_NAME)

# 2. Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# 3. Initialize vector store
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

# 4. Retrieve relevant documents
def retrieve_documents(query: str, k: int = 4):

    documents = vector_store.similarity_search(
        query=query,
        k=k
    )

    return documents


# 5. Test database connection
if __name__ == "__main__":
    print(index.describe_index_stats())