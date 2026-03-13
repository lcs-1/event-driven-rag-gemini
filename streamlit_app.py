import asyncio
from pathlib import Path
import time
import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

load_dotenv()

st.set_page_config(page_title="Triple-Retriever RAG", page_icon="🧠", layout="wide")

@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_bytes = file.getbuffer()
    file_path.write_bytes(file_bytes)
    return file_path

async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )

async def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )
    return result[0]

def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")

def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])

def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s)

# --- UI Layout ---
st.title("📄 Triple-Retriever RAG System")
st.markdown("### Vector Search + Keyword Search + Knowledge Graph")

with st.sidebar:
    st.header("Upload Document")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)
    if uploaded is not None:
        with st.spinner("Processing ingestion..."):
            path = save_uploaded_pdf(uploaded)
            asyncio.run(send_rag_ingest_event(path))
            time.sleep(0.3)
        st.success(f"Ingestion started for: {path.name}")

st.divider()

with st.form("rag_query_form"):
    st.write("### Ask a Question")
    question = st.text_input("Enter your query here", placeholder="e.g., What are the relationships between the entities mentioned?")
    top_k = st.slider("Context chunks (Vector/Keyword)", min_value=1, max_value=15, value=5)
    submitted = st.form_submit_button("Generate Answer")

    if submitted and question.strip():
        with st.spinner("Analyzing across all three retrieval layers..."):
            # Send event to Inngest
            event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
            # Poll for the fused output from main.py
            output = wait_for_run_output(event_id)
            
            answer = output.get("answer", "(No answer generated)")
            graph_context = output.get("graph_context", "No relationship data found.")
            hybrid_contexts = output.get("hybrid_contexts", [])
            sources = output.get("sources", [])

        # 1. Display Final Answer
        st.markdown("---")
        st.subheader("🤖 Generated Answer")
        st.write(answer)

        # 2. Display Retrieval Transparency (Triple-Retrieval)
        st.write("---")
        st.subheader("🔍 Retrieval Insights")
        
        tab1, tab2 = st.tabs(["🌐 Knowledge Graph (Neo4j)", "📄 Hybrid Text (Vector + Keyword)"])
        
        with tab1:
            st.markdown("**Graph Reasoning:**")
            st.info(graph_context)
            st.caption("This context was retrieved by converting your query into Cypher and querying Neo4j.")

        with tab2:
            st.markdown("**Retrieved Chunks:**")
            for i, chunk in enumerate(hybrid_contexts):
                with st.expander(f"Source Chunk {i+1}"):
                    st.write(chunk)
            
            if sources:
                st.markdown("**Sources Used:**")
                for s in set(sources):
                    st.code(s)