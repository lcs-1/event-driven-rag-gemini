from google import genai
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

load_dotenv()

client = genai.Client()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072

reader = PDFReader()

splitter = SentenceSplitter(
    chunk_size=400,
    chunk_overlap=50
)

def load_and_chunk_pdf(path: str):
    docs = reader.load_data(file=path)

    texts = [d.text for d in docs if getattr(d, "text", None)]

    chunks = []

    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks


def embed_texts(texts: list[str], batch_size=50):

    vectors = []

    for i in range(0, len(texts), batch_size):

        batch = texts[i:i+batch_size]

        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
        )

        vectors.extend([item.values for item in response.embeddings])

    return vectors


def extract_graph_data(chunks: list[str]):

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    transformer = LLMGraphTransformer(llm=llm)

    batch_size = 25
    docs = []

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i+batch_size]

        docs.append(
            Document(page_content="\n".join(batch))
        )

    return transformer.convert_to_graph_documents(docs)