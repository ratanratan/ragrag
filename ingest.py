
import os
from pathlib import Path
import shutil

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Read all PDF files from data folder
pdf_files = list(Path("data").glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError("No PDF files found in data folder.")

documents = []
#for loop iterating each PDF file 
for pdf_file in pdf_files:
    loader = PyPDFLoader(str(pdf_file))
    doc = loader.load()
    documents.extend(doc); 

print("\nTotal PDF Pages:", len(documents))
##################################################################

# STEP 3: Create chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# give the documents to spilter 
chunks = splitter.split_documents(documents);
print("Total Chunks:", len(chunks))

# STEP 4: Create embedding model : responsible to convert the chuns into numeric vector 
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
CHROMA_DIR = "./chroma_db";
COLLECTION_NAME = "company_hr_policies"  

if Path(CHROMA_DIR).exists():
    shutil.rmtree(CHROMA_DIR)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_DIR
)
print("The Vector Database is ready......")