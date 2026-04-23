from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings


def get_retriever():
    print("Loading embedding model...")
    embedding_model = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    print("Connecting to DB...")
    db = Chroma(
        persist_directory="../db",
        embedding_function=embedding_model
    )

    print("Retriever ready!")
    retriever = db.as_retriever(search_kwargs={"k": 3})
    return retriever


def query_retriever(query):
    print(f"\nQuery: {query}")

    retriever = get_retriever()
    results = retriever.invoke(query)

    print(f"\nResults found: {len(results)}")

    if not results:
        print("❌ No results found!")
        return

    print("\n🔍 Top Results:\n")
    for i, doc in enumerate(results):
        print(f"{i+1}. {doc.page_content[:300]}\n")
        
if __name__ == "__main__":
    print("Starting retrieval test...")
    query_retriever("leave policy")