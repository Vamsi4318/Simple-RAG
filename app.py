import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langgraph.graph import StateGraph, END
import tempfile
import os
from typing import TypedDict

os.environ["GOOGLE_API_KEY"] = "AIzaSyBDpe50LkXZsqUGWUVL03Gh_8_5rxtN5Yk"
class RAGState(TypedDict):
    query: str
    context: str
    answer: str
    sources: list
# Streamlit UI
st.title("📚 RAG Framework using LangGraph + Gemini")

uploaded_file = st.file_uploader("Upload a document (PDF, TXT, or DOCX)", type=["pdf", "txt", "docx"])
user_query = st.text_input("Ask a question about your document")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    # Load the document
    file_type = uploaded_file.name.split(".")[-1].lower()
    if file_type == "pdf":
        loader = PyPDFLoader(file_path)
    elif file_type == "txt":
        loader = TextLoader(file_path)
    elif file_type == "docx":
        loader = Docx2txtLoader(file_path)
    else:
        st.error("Unsupported file type.")
        st.stop()

    documents = loader.load()

    # Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Create embeddings and vector store using Gemini
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    st.success("✅ Document processed successfully!")

    # --- Define LangGraph workflow ---
    def retrieve(state):
        query = state["query"]
        results = retriever.get_relevant_documents(query)
        state["context"] = "\n\n".join([r.page_content for r in results])
        return state

    def generate(state):
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
        prompt = f"""
        You are a helpful AI assistant.
        Answer the question using the provided context.

        Context:
        {state['context']}

        Question: {state['query']}
        """
        response = llm.invoke(prompt)
        state["answer"] = response.content
        return state

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    graph.set_entry_point("retrieve")

    rag_app = graph.compile()

    if st.button("Run RAG"):
        if user_query.strip() == "":
            st.warning("Please enter a question.")
        else:
            result = rag_app.invoke({"query": user_query})
            st.subheader("💬 Answer")
            st.write(result["answer"])
else:
    st.info("Please upload a file to begin.")
