# 🧠 Event-Driven RAG Agent with Gemini & Inngest

A robust, asynchronous Retrieval-Augmented Generation (RAG) pipeline built with FastAPI, Inngest, Qdrant, and Google's Gemini AI. 

This project allows users to ingest PDF documents into a vector database via background jobs and query them using state-of-the-art LLMs. By leveraging Inngest's event-driven orchestration, the ingestion and querying pipelines are highly resilient, scalable, and fault-tolerant.



## ✨ Key Features

* **Asynchronous PDF Ingestion:** Uploads, parses, and chunks PDFs in the background without blocking the main API thread.
* **Resilient Workflows:** Uses Inngest step functions (`ctx.step.run`) to isolate tasks (e.g., loading, embedding, upserting). If the vector database times out, the system retries *only* the upsert step, saving compute and API costs.
* **Smart Rate Limiting:** Built-in Inngest throttling and rate limiting to prevent API spam and handle massive document backlogs gracefully.
* **High-Dimensional Embeddings:** Utilizes Google's `gemini-embedding-001` (3072 dimensions) for highly accurate semantic search.
* **Context-Aware AI Responses:** Queries Google's lightning-fast `gemini-2.5-flash` model, strictly grounding the AI's answers in the retrieved PDF context to prevent hallucinations.

## 🛠️ Tech Stack

* **Web Framework:** [FastAPI](https://fastapi.tiangolo.com/)
* **Orchestration & Background Jobs:** [Inngest](https://www.inngest.com/)
* **LLM & Embeddings:** [Google GenAI SDK](https://ai.google.dev/) (Gemini)
* **Vector Database:** [Qdrant](https://qdrant.tech/)
* **Data Parsing:** [LlamaIndex](https://www.llamaindex.ai/) (`PDFReader`, `SentenceSplitter`)
* **Data Validation:** Pydantic

---

## 🎓 Concepts Learned & Applied

Building this project provided hands-on experience with several advanced AI and backend engineering concepts:

1. **Retrieval-Augmented Generation (RAG):** Understood the end-to-end flow of grounding LLMs in private data. I learned how to bridge the gap between static documents and dynamic, conversational AI.
2. **Event-Driven Architecture:** Shifted from traditional synchronous REST API calls to event-driven background processing using Inngest. Learned how to trigger functions via events (`rag/ingest_pdf`) rather than direct HTTP requests.
3. **Step Orchestration & Fault Tolerance:** Discovered the power of breaking code down into isolated steps. By wrapping LlamaIndex operations and Qdrant DB calls in Inngest steps, I learned how to build self-healing pipelines that automatically retry upon failure.
4. **Vector Embeddings & Semantic Search:** Learned how to convert raw text into 3072-dimensional arrays (vectors) and store them in a Vector DB (Qdrant). Grasped the concept of cosine similarity / dot product to find contexts relevant to a user's question.
5. **Data Chunking Strategies:** Used LlamaIndex's `SentenceSplitter` to manage token limits and optimize context retrieval by chunking large PDFs with strategic overlaps.
6. **Prompt Engineering for Grounding:** Wrote strict system instructions (`"You answer questions using only the provided context."`) to effectively constrain the LLM and eliminate hallucinations.

---