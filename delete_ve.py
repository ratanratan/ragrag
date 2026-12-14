import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="your_collection_name"
)

# Delete only leave policy chunks
collection.delete(
    where={"source": "leave_policy.pdf"}
)

print("Leave policy vectors deleted!")
print("Remaining documents:", collection.count())