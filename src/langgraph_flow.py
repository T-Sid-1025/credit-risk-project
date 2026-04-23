from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()


# ✅ STATE (data flowing in graph)
class GraphState(TypedDict):
    query: str
    context: str
    answer: str
    decision: str


# 🔍 RETRIEVAL NODE
def retrieve(state: GraphState):
    print("\n🔍 Retrieving relevant documents...")

    embedding_model = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory="../db",
        embedding_function=embedding_model
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})

    docs = retriever.invoke(state["query"])
    context = "\n\n".join([doc.page_content for doc in docs])

    return {"context": context}


# 🧠 GRADER NODE (decision making)
def grade(state: GraphState):
    print("\n🧠 Evaluating context relevance...")

    query = state["query"].lower()
    context = state["context"].lower()

    # simple keyword match check
    if any(word in context for word in query.split()):
        print("✅ Relevant context → LLM")
        return {"decision": "llm"}
    else:
        print("⚠️ Irrelevant query → HUMAN")
        return {"decision": "human"}
    
# 🤖 LLM NODE
def generate(state: GraphState):
    print("\n🤖 Generating answer using LLM...")

    llm = ChatGroq(
        model="llama-3.1-8b-instant"
    )

    prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support assistant.

Use ONLY the given context to answer the question.

Context:
{context}

Question:
{query}

Answer clearly:
""")

    chain = prompt | llm

    response = chain.invoke({
        "context": state["context"],
        "query": state["query"]
    })

    return {"answer": response.content}


# 👨‍💻 HUMAN NODE (HITL)
def human(state: GraphState):
    print("\n👨‍💻 Escalating to Human Support...")

    return {
        "answer": "⚠️ This query requires human assistance. Please contact support."
    }


# 🔁 BUILD GRAPH
builder = StateGraph(GraphState)

builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade)
builder.add_node("generate", generate)
builder.add_node("human", human)

builder.set_entry_point("retrieve")

builder.add_edge("retrieve", "grade")

builder.add_conditional_edges(
    "grade",
    lambda state: state["decision"],
    {
        "llm": "generate",
        "human": "human"
    }
)

builder.set_finish_point("generate")
builder.set_finish_point("human")

graph = builder.compile()


# ▶️ RUN SYSTEM
if __name__ == "__main__":
    while True:
        query = input("\n💬 Ask your question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        result = graph.invoke({
            "query": query
        })

        print("\n🎯 Final Answer:\n")
        print(result["answer"])