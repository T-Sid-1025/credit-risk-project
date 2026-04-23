import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()


def get_retriever():
    embedding_model = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory="../db",
        embedding_function=embedding_model
    )

    return db.as_retriever(search_kwargs={"k": 3})


def generate_answer(query):
    retriever = get_retriever()
    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    llm = ChatGroq(
    model="llama-3.1-8b-instant"
)
    prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support assistant.

Use ONLY the provided context to answer the question.

Context:
{context}

Question:
{question}

Answer clearly and professionally:
""")

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": query
    })

    print("\n🤖 Answer:\n")
    print(response.content)


if __name__ == "__main__":
    while True:
        query = input("\nAsk your question (type 'exit' to quit): ")
        if query.lower() == "exit":
            break
        generate_answer(query)