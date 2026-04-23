import streamlit as st
from langgraph_flow import graph

st.set_page_config(page_title="RAG Customer Support Bot", layout="centered")

st.title("🤖 Customer Support Assistant")
st.write("Ask questions from your policy document")

# user input
query = st.text_input("Enter your question:")

if st.button("Ask"):
    if query:
        with st.spinner("Thinking..."):
            result = graph.invoke({"query": query})
            st.success("Answer:")
            st.write(result["answer"])
    else:
        st.warning("Please enter a question")