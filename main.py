import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid

from data_loader import load_and_chunk_pdf, embed_texts, extract_graph_data
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGUpsertResult
from google import genai

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_neo4j import Neo4jGraph

load_dotenv()

client = genai.Client()

# GLOBAL NEO4J CONNECTION
graph = Neo4jGraph(database="e9fc3868")

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):

    def _load(ctx):

        pdf_path = ctx.event.data.get("pdf_path")

        source_id = ctx.event.data.get("source_id", pdf_path)

        chunks = load_and_chunk_pdf(pdf_path)

        return {"chunks": chunks, "source_id": source_id}


    def _upsert_all(data):

        chunks = data["chunks"]
        source_id = data["source_id"]

        # VECTOR UPSERT

        vecs = embed_texts(chunks)

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]

        payloads = [
            {"source": source_id, "text": chunks[i]}
            for i in range(len(chunks))
        ]

        QdrantStorage().upsert(ids, vecs, payloads)

        # GRAPH UPSERT

        graph_docs = extract_graph_data(chunks[:30])
        graph.add_graph_documents(graph_docs)

        return {"ingested": len(chunks)}


    chunks_and_src = await ctx.step.run("load", lambda: _load(ctx))

    result = await ctx.step.run("ingest", lambda: _upsert_all(chunks_and_src))

    return result



@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):

    question = ctx.event.data["question"]

    top_k = int(ctx.event.data.get("top_k", 3))

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    store = QdrantStorage().get_hybrid_store(embeddings)
    try:
        hybrid_docs = store.similarity_search(question, k=top_k)
    except Exception as e:
        print("Hybrid search failed:", e)
        hybrid_docs = []

    contexts = [d.page_content for d in hybrid_docs] if hybrid_docs else []

    sources = [d.metadata.get("source", "unknown") for d in hybrid_docs] if hybrid_docs else []

    # SIMPLE GRAPH LOOKUP

    try:
        graph_result = graph.query(
            """
            MATCH (n)-[r]->(m)
            RETURN n.name as source, type(r) as relation, m.name as target
            LIMIT 10
            """
        )
    except Exception:
        graph_result = []

    graph_context = str(graph_result)

    context_block = "\n".join(contexts)

    prompt = f"""
Use the following context to answer the question.

Context:
{context_block}

Graph relations:
{graph_context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": sources,
        "graph_context": graph_context,
        "hybrid_contexts": contexts
    }


app = FastAPI()

inngest.fast_api.serve(
    app,
    inngest_client,
    [rag_ingest_pdf, rag_query_pdf_ai]
)