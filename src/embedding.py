from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from chunking import chunk_documents


def create_vector_store(file_path):
    chunks = chunk_documents(file_path)

    embedding_model = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="../db"
    )

    db.persist()
    print("Vector DB created successfully!")

    return db


if __name__ == "__main__":
    create_vector_store("../data/policy.pdf")