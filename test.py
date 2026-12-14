

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read all the docs store in List format. 
pdf_files = Path("data").glob("*.pdf")

documents = []; 
for  pdf_file in pdf_files:
    loader = PyPDFLoader(str(pdf_file))
    docs = loader.load()
    documents.extend(docs);

# 2. Create chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

#  we are giving the docs to Spliter
chunks = splitter.split_documents(documents); 

print("\nTotal PDF Pages:", len(documents))
print("Total Chunks:", len(chunks))

for number, chunk in enumerate(chunks, start=1):
    print(f"\n========== CHUNK {number} ==========")
    print(chunk.page_content)
    print("Metadata:", chunk.metadata)



# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import PyPDFLoader

# # 1. Read PDF
# loader = PyPDFLoader("data/maternity_polic.pdf")
# documents = loader.load(); 

# # 2. Create chunks
# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=100
# )

# # we are giving the docs to Spliter
# chunks = splitter.split_documents(documents); 

# #Print the cunks 
# print("Documents:", len(documents))
# print("Chunks:", len(chunks))

# for number, chunk in enumerate(chunks, start=1):
#     print(f"\n========== CHUNK {number} ==========")
#     print(chunk.page_content)
#     print("Metadata:", chunk.metadata)