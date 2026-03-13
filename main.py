import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os
import datetime

# Updated Imports
from data_loader import load_and_chunk_pdf, embed_texts, extract_graph_data
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
from google import genai

# LangChain Gemini & Neo4j Integration
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain

load_dotenv()

inngest_client = inngest.Inngest(
    app_id = "rag_app",
    logger = logging.getLogger("uvicorn"),
    is_production = False,
    serializer = inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id = "RAG: Ingest PDF",
    trigger = inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data.get("pdf_path")
        if not pdf_path:
            raise ValueError("Missing 'pdf_path' in event data")
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert_all(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        
        # 1. Vector Upsert (Qdrant)
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        
        # 2. Knowledge Graph Upsert (Neo4j)
        graph = Neo4jGraph(database="e9fc3868") # Automatically uses NEO4J_URI/USER/PWD from .env
        graph_docs = extract_graph_data(chunks)
        graph.add_graph_documents(graph_docs)
        
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("triple-ingest", lambda: _upsert_all(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id = "RAG: Query PDF",
    trigger = inngest.TriggerEvent(event = "rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    def _triple_search(question: str, top_k: int):
        # 1 & 2: Hybrid Search (Vector + Keyword) via Qdrant
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        store = QdrantStorage().get_hybrid_store(embeddings)
        hybrid_docs = store.similarity_search(question, k=top_k)
        
        # 3. Knowledge Graph Search via Neo4j
        graph = Neo4jGraph(database="e9fc3868")
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        chain = GraphCypherQAChain.from_llm(llm=llm, graph=graph, allow_dangerous_requests=True)
        graph_context = chain.invoke({"query": question})["result"]
        
        return {
            "hybrid_contexts": [d.page_content for d in hybrid_docs],
            "graph_context": graph_context,
            "sources": [d.metadata.get("source", "unknown") for d in hybrid_docs]
        }

    retrieval = await ctx.step.run("triple-retrieval", lambda: _triple_search(question, top_k))

    # Combine all retrieved contexts for the LLM
    context_block = f"GRAPH KNOWLEDGE: {retrieval['graph_context']}\n\nDOCUMENT CHUNKS:\n" + \
                    "\n".join(f"- {c}" for c in retrieval['hybrid_contexts'])
    
    user_content = (
        "Use the following combined context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context provided."
    )

    def _call_gemini(prompt: str) -> str:
        client = genai.Client()
        response = client.models.generate_content(
            model="gemini-2.0-flash", 
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1024,
                system_instruction="You are a helpful assistant. Use only the provided context."
            )
        )
        return response.text

    answer = await ctx.step.run("llm-answer", lambda: _call_gemini(user_content))

    return {
        "answer": answer, 
        "sources": retrieval["sources"], 
        "graph_context": retrieval["graph_context"],
        "hybrid_contexts": retrieval["hybrid_contexts"]
    }

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])