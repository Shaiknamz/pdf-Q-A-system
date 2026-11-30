import streamlit as st
import os
import cohere

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS

# Title
st.title("📄 PDF Q&A Chatbot")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:
    # Save file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    # Embeddings
    embeddings = CohereEmbeddings(
        cohere_api_key=os.getenv("COHERE_API_KEY"),
        model="embed-english-v3.0"
    )

    # Vector DB
    db = FAISS.from_documents(chunks, embeddings)

    st.success("PDF processed successfully!")

    # Question input
    query = st.text_input("Ask a question:")

    if query:
        # Retrieve top 3 chunks
        results = db.similarity_search(query, k=3)

        context = "\n".join([doc.page_content for doc in results])

        # Cohere client
        co = cohere.Client(os.getenv("COHERE_API_KEY"))

        response = co.chat(
            message=f"""
            Answer the question based on the context below.

            Context:
            {context}

            Question: {query}
            """
        )

        st.subheader("Answer:")
        st.write(response.text)