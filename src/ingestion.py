from langchain_community.document_loaders import PyPDFLoader

def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    print(f"Loaded {len(documents)} pages")
    return documents


if __name__ == "__main__":
    docs = load_pdf("../data/policy.pdf")
    print(docs[0].page_content[:300])