import hashlib
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

KB_DIR = Path(__file__).resolve().parent.parent / "kb"
CHROMA_DIR = Path(__file__).resolve().parent.parent / ".chroma"
COLLECTION = "help-centre"

log = logging.getLogger("ingest")

def load_and_split() -> list[Document]:
    by_heading = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")])
    by_size =  RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs: list[Document] = []
    for path in sorted(KB_DIR.glob("*.md")):
        for section in by_heading.split_text(path.read_text(encoding="utf-8")):
            section.metadata["source"] = path.name
            docs.append(section)
    chunks = by_size.split_documents(docs)
    return chunks

def chunk_id(doc: Document) -> str:
    return hashlib.sha256(f"{doc.metadata['source']}|{doc.page_content}".encode()).hexdigest()[:16]

def build_store() -> Chroma:
    return Chroma(
        collection_name = COLLECTION,
        embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
        persist_directory=str(CHROMA_DIR),  # omit → in-memory (tests)
        collection_metadata={"hnsw:space": "cosine"}
    )

def ingest() -> None:
    chunks = load_and_split()
    store = build_store()
    store.add_documents(documents=chunks, ids = [chunk_id(c) for c in chunks])
    log.info("collection %s now has %d chunks", COLLECTION, store._collection.count())

if __name__ == "__main__":
    ingest()

