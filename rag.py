

import os
from urllib import response

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# This line load the env file 
load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db");
COLLECTION_NAME = "company_hr_policies";

TOP_K = int(os.getenv("TOP_K"))


def ask_question(question: str) -> dict:
    # 1. Check database
    if not os.path.isdir(CHROMA_DIR):
        raise RuntimeError("Vector database not found. Run python ingest.py first.")

    
    embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

     # 2. Connect to DB: give the 3-values, 1. Collection name 2. DB directry name 3. Embeeding model obj
    db = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    # 3. Ask the question to DB Retrieve relevant chunks
    results = db.similarity_search(question, k=TOP_K);


    # prepare the Context 
    context_parts = []
    sources = []

    for document in results:
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", 0) + 1

        # Build context
        context_parts.append(
            f"Source: {source}, Page: {page}\n"
            f"{document.page_content}"
        )

        # Store source information
        sources.append({
            "document": source,
            "page": page
        })

    context = "\n\n".join(context_parts)

    # give the above vector db results to LLM 
#     prompt = f"""
# You are a company HR assistant.

# Answer the employee's question using ONLY the
# provided company policy context.

# STRICT RULES:
# 1. Give the answer in maximum 3 sentences.
# 2. Use simple and clear English.
# 3. Answer only what the employee asked.
# 4. Do not provide unnecessary explanations.
# 5. Do not repeat the question.
# 6. Do not add assumptions or external information.
# 7. If information is unavailable, say:
#    "This information is not available in the
#    provided company policies. ask only HR related information so that i can help you thanyou"

# COMPANY POLICY CONTEXT:
# {context}

# EMPLOYEE QUESTION:
# {question}

# ANSWER:
# """

    # list of dicts to take the roles 
    messages = [
    {
        "role": "system",
        "content": """
You are a helpful Company HR Assistant.

Your task is to answer employee questions
based strictly on the provided company policy context.

IMPORTANT INSTRUCTIONS:

1. Give a direct and clear answer.
2. Use simple and professional English.
3. Answer only what the employee asks.
4. Keep the answer within 2 to 3 sentences.
5. Include only relevant policy information.
6. Do not add unnecessary explanations or warnings.
7. Do not mention that the document is fictional,
   a training sample, or a reference document.
8. Do not discuss missing conditions unless the
   employee specifically asks about eligibility.
9. Do not invent any policy information.
10. If the answer is not available in the context,
    respond exactly:
    "This information is not available in the
    provided company policies."

Return only the final answer.
"""
    },
    {
        "role": "user",
        "content": f"""
COMPANY POLICY CONTEXT:
{context}

EMPLOYEE QUESTION:
{question}
"""
    }
]

    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL"),
        temperature=1,
    )

    #invoke the LLM by giving the prompt
    # response = llm.invoke(prompt);
    response = llm.invoke(messages);
    
     # 7. Return answer and sources
    return {
        "answer": response.content,
        "sources": sources
    }

if __name__ == "__main__":
     print("\n===== COMPANY HR RAG ASSISTANT =====")
     while True:
        question = input("\nAsk your question (or type exit): ")

        if question.lower() == "exit":
            print("Thank you! Goodbye.")
            break

        result = ask_question(question);
        print(result['answer']);

        for source in result["sources"]:
            print(
                f"Document: {source['document']} | "
                f"Page: {source['page']}"
            )
