"""Read all saved PDFs, split their text, and store embeddings in ChromaDB."""

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    PDF_DIR,
    VECTOR_DB_DIR,
)


def get_embeddings() -> OllamaEmbeddings:
    """Create the local embedding model connection."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def ingest_pdfs() -> dict:
    """Index every PDF currently saved in data/pdfs."""
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files were found. Add PDF files to this folder: {PDF_DIR}"
        )

    all_documents = []
    loaded_files = []
    skipped_files = []

    # Load each PDF and keep its filename and page number as metadata.
    for pdf_path in pdf_files:
        try:
            loader = PyMuPDFLoader(str(pdf_path))
            pages = loader.load()

            for page_document in pages:
                page_document.metadata["source"] = pdf_path.name
                original_page = page_document.metadata.get("page", 0)
                page_document.metadata["page_number"] = int(original_page) + 1

                # Ignore pages that contain no readable text.
                if page_document.page_content.strip():
                    all_documents.append(page_document)

            loaded_files.append(pdf_path.name)

        except Exception as error:
            skipped_files.append(f"{pdf_path.name}: {error}")

    if not all_documents:
        details = "\n".join(skipped_files)
        raise ValueError(f"No readable PDF text was found. {details}")

    # Split long pages into smaller overlapping text chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(all_documents)

    if not chunks:
        raise ValueError("The PDF files did not produce any text chunks.")

    # Rebuild the vector database using all PDFs in the folder.
    # This avoids storing duplicate chunks when the user indexes again.
    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DB_DIR),
    )

    return {
        "pdf_count": len(loaded_files),
        "page_count": len(all_documents),
        "chunk_count": len(chunks),
        "loaded_files": loaded_files,
        "skipped_files": skipped_files,
    }


if __name__ == "__main__":
    try:
        result = ingest_pdfs()
        print("\nPDF indexing completed successfully.")
        print(f"PDF files: {result['pdf_count']}")
        print(f"Pages loaded: {result['page_count']}")
        print(f"Text chunks created: {result['chunk_count']}")
        for filename in result["loaded_files"]:
            print(f" - {filename}")

        if result["skipped_files"]:
            print("\nSome files could not be read:")
            for message in result["skipped_files"]:
                print(f" - {message}")

    except Exception as error:
        print(f"\nIndexing failed: {error}")
        raise
