import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --- UI Configuration ---
st.set_page_config(page_title="DocuMind :) ", page_icon="📄")
st.title("📄 DocuMind : Grounded PDF Q&A (RAG)")
st.write("Upload a PDF, and I will answer questions based ONLY on its content.")

# --- LLM Initialization ---
# Using Groq for ultra-low latency inference (openai/gpt -oss)

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="openai/gpt-oss-120b")

# --- Document Processing Pipeline ---
pdf_files = ["document.pdf", "document2.pdf"]

if st.button("Build Knowledge Base"):
    with st.spinner("Reading PDFs and building Vector Database..."):

        documents = []
# --- PDF loading ---
        for pdf_file in pdf_files:
            loader = PyPDFLoader(pdf_file)
            pages = loader.load()

            for page in pages:
                page.metadata["source"] = pdf_file
            documents.extend(pages)

# --- Chunking stratergy : 1000 chars with 200 size overlap to preserve context across boundaries---
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # --- Storing all PDF chunks in one FAISS database ---
        vectorstore = FAISS.from_documents(chunks, embeddings)
        st.session_state.vectorstore = vectorstore

        st.success(
            f"Success! Loaded {len(pdf_files)} PDFs "
            f"and processed {len(chunks)} chunks."
        )
else:
    st.warning("Please upload at least one pdf first. ")

import time

if "vectorstore" in st.session_state:
    st.divider()
    user_question = st.text_input("What do you want to know from the PDF?")
    
    if st.button("Ask Questions"):
        if user_question:
            with st.spinner("Searching document and getting you the answer..."):
                start_time = time.time() 
                
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm, 
                    chain_type="stuff", 
    # --- Getting Top 3 chunks
                    retriever=st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3}),
                    return_source_documents=True
                )
                
    # --- Strict prompt to enforce grounding and to prevent the halucination ---
                from langchain_core.prompts import PromptTemplate
                template = """You are a strict university professor. Answer the question using ONLY the context. If the answer is not there, say 'Read the syllabus, student.' Format your answer in exactly 3 bullet points.
                
                Context: {context}
                Question: {question}
                Helpful Answer:"""
                PROMPT = PromptTemplate(template=template, input_variables=["context", "question"])

                result = qa_chain.invoke({"query": user_question})
                
                end_time = time.time() 
                response_time_ms = round((end_time - start_time) * 1000, 2)
                
    # --- Display the results ---

                st.subheader("💡 Answer:")
                st.write(result["result"])
                st.info(f"⚡ Retrieval & Generation Time: **{response_time_ms} ms**")
                
                with st.expander("🔍 See the exact text chunks the AI read"):
                    for i, doc in enumerate(result["source_documents"]):
                        st.write(f"**Source Chunk {i+1} (Relevance Score):**")
                        st.write(doc.page_content[:300] + "...") 