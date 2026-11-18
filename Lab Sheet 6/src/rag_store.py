"""Local document indexing and retrieval for the university RAG tool."""

from pathlib import Path
import hashlib
import json
import shutil

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from src.config import DOCS_DIR, OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL, VECTOR_DB_DIR

MANIFEST_PATH = VECTOR_DB_DIR / "source_manifest.json"


def _read_source_files() -> tuple[list[Document], str]:
    documents = []
    digest = hashlib.sha256()
    supported = {".txt", ".md", ".pdf"}
    files = sorted(path for path in DOCS_DIR.rglob("*") if path.is_file() and path.suffix.lower() in supported)
    for file_path in files:
        relative = str(file_path.relative_to(DOCS_DIR))
        digest.update(relative.encode("utf-8"))
        digest.update(file_path.read_bytes())
        if file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(page_content=text, metadata={"source": relative, "page": page_number}))
        else:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": relative, "page": 1}))
    return documents, digest.hexdigest()


def get_vector_store() -> Chroma:
    """Build or load a persistent Chroma vector store."""
    source_documents, fingerprint = _read_source_files()
    if not source_documents:
        raise FileNotFoundError(f"No .pdf, .txt or .md files found in {DOCS_DIR}")

    embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    old_fingerprint = None
    if MANIFEST_PATH.exists():
        try:
            old_fingerprint = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("fingerprint")
        except Exception:
            old_fingerprint = None

    if old_fingerprint == fingerprint and VECTOR_DB_DIR.exists():
        return Chroma(
            collection_name="university_handbook",
            persist_directory=str(VECTOR_DB_DIR),
            embedding_function=embeddings,
        )

    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(source_documents)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="university_handbook",
        persist_directory=str(VECTOR_DB_DIR),
    )
    MANIFEST_PATH.write_text(json.dumps({"fingerprint": fingerprint}, indent=2), encoding="utf-8")
    return store


def search_university_documents(query: str, k: int = 4) -> str:
    """Return relevant document passages with file and page details."""
    store = get_vector_store()
    results = store.similarity_search(query, k=k)
    if not results:
        return "No relevant university information was found in the knowledge base."
    output = []
    for index, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page", "unknown")
        output.append(f"[Result {index} | Source: {source} | Page: {page}]\n{doc.page_content}")
    return "\n\n".join(output)
