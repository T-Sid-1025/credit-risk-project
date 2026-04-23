from langchain_text_splitters import RecursiveCharacterTextSplitter
from ingestion import load_pdf

def chunk_documents(file_path):
    documents = load_pdf(file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents("../data/policy.pdf")
    print("\nSample Chunk:\n")
    print(chunks[0].page_content)