from google import genai
from inngest._internal.client_lib import client
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

load_dotenv()

client = genai.Client()
reader = PDFReader()
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000,chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model = EMBED_MODEL,
        contents = texts,
    )

    return [item.values for item in response.embeddings]

def extract_graph_data(chunks: list[str]):
    # Use Gemini for graph extraction
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash") 
    transformer = LLMGraphTransformer(llm=llm)
    docs = [Document(page_content=c) for c in chunks]
    return transformer.convert_to_graph_documents(docs)
