# 📂 Multi-Document AI Q&A Assistant (RAG)
An intellegent, Retrieval-Augmented Generation (RAG) application that allows users to upload multiple pdf's and asks content specific questions receiving accurate mostly, hallucination-free answers mostly in real-time.


🔗 * LIVE DEMO : * [https://mvgapp6canmvzlsjsviomg.streamlit.app/]

## 🚀 Features
- * Multi-Document Support:* Process and query across multiple PDFs simultaneously.
- * Hallucination Prevention:* Strict system prompting ensures the AI only answers using the provided text.
- * High Performance:* Optimized FAISS(Facebook AI Simialrity Search)vector retrieval achieving sub-500ms response times.
- * Source Transparency:* Displays the exact text chunks used to generate the answer for full traceability.

## 🛠️ Tech Stack
- * Backend/AI:*  Python, LangChain, Groq API (openai/gpt - oss)
- * Vector Database:*  FAISS (Facebook AI Similarity Search)
- * Frontend:*  Streamlit

## 🏗️ How It Works (The RAG Pipeline)
1. * Ingest:*  User uploads PDF(s).
2. * Chunk & Embed:*  Text is split into 1000-character chunks and converted to vector embeddings.
3. * Store:*  Embeddings are indexed in a local FAISS vector database.
4. * Retrieve & Generate:*  User queries are embedded, matched against the database (top-k=3), and passed to the LLM with a strict prompt to generate the final answer.

## 💻 How to Run Locally
1. Clone the repository: `git clone https://github.com/your-username/your-repo.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Groq API key to the `app.py` file.
4. Run the app: `streamlit run app.py`