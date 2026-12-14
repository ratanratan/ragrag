
import chromadb

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# List all collections
collections = client.list_collections()

print("\n===== CHROMADB INFORMATION =====")

for collection in collections:
    print("\nCollection:", collection.name)
    # Number of records
    print("Total Documents:", collection.count())
    # Retrieve stored information
    data = collection.get(include=["documents", "metadatas", "embeddings"])
    print("\nIDs:", data["ids"])
    print("\nDocuments:", data["documents"])
    print("\nMetadata:", data["metadatas"])
    print("\nEmbeddings:", data["embeddings"])