"""Retrieve relevant PDF text and generate an answer with the local Ollama LLM."""

from datetime import datetime

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import (
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RESULTS_FILE,
    TOP_K,
    VECTOR_DB_DIR,
)


def get_vector_store() -> Chroma:
    """Open the ChromaDB collection saved by ingest.py."""
    if not VECTOR_DB_DIR.exists():
        raise FileNotFoundError(
            "The knowledge base has not been created. Upload PDFs and index them first."
        )

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
    )


def get_source_list(documents: list) -> list[str]:
    """Create a unique list of source PDF names and page numbers."""
    sources = []
    seen = set()

    for document in documents:
        filename = document.metadata.get("source", "Unknown PDF")
        page_number = document.metadata.get("page_number", "Unknown")
        source_text = f"{filename} (page {page_number})"

        if source_text not in seen:
            seen.add(source_text)
            sources.append(source_text)

    return sources


def save_result(question: str, answer: str, sources: list[str]) -> None:
    """Append each question and answer to Results.txt."""
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    source_text = "\n".join(f"- {source}" for source in sources)
    if not source_text:
        source_text = "- No source pages were returned."

    result_block = (
        f"\n{'=' * 70}\n"
        f"DATE AND TIME: {timestamp}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"ANSWER:\n{answer}\n\n"
        f"SOURCES:\n{source_text}\n"
    )

    with RESULTS_FILE.open("a", encoding="utf-8") as result_file:
        result_file.write(result_block)


def answer_question(question: str) -> tuple[str, list[str]]:
    """Answer a question using retrieved content from the indexed PDFs."""
    question = question.strip()

    if not question:
        raise ValueError("Please enter a question.")

    vector_store = get_vector_store()
    relevant_documents = vector_store.similarity_search(question, k=TOP_K)

    if not relevant_documents:
        answer = "I could not find relevant information in the uploaded PDF documents."
        sources = []
        save_result(question, answer, sources)
        return answer, sources

    # Add the filename and page number before each retrieved text section.
    context_parts = []
    for index, document in enumerate(relevant_documents, start=1):
        filename = document.metadata.get("source", "Unknown PDF")
        page_number = document.metadata.get("page_number", "Unknown")
        context_parts.append(
            f"[Document {index}: {filename}, page {page_number}]\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    # Keep the answer grounded in the retrieved PDF content.
    prompt = f"""You are a helpful University Knowledge Assistant.

Answer the user's question using ONLY the information in the CONTEXT below.
Do not invent facts or use outside knowledge.
If the context does not contain the answer, clearly say:
"I could not find this information in the uploaded documents."
Use simple, clear English.
When possible, mention the document name and page number that support the answer.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    llm = ChatOllama(model=CHAT_MODEL, temperature=0)
    response = llm.invoke(prompt)

    # Convert the model response into plain text.
    answer = response.content
    if not isinstance(answer, str):
        answer = str(answer)

    sources = get_source_list(relevant_documents)
    save_result(question, answer, sources)

    return answer, sources


if __name__ == "__main__":
    print("University RAG Assistant")
    print("Type 'exit' to stop.\n")

    while True:
        user_question = input("Ask a university question: ").strip()

        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_question:
            print("Please enter a question.\n")
            continue

        try:
            answer, sources = answer_question(user_question)
            print(f"\nAnswer:\n{answer}")
            print("\nSources:")
            for source in sources:
                print(f"- {source}")
            print(f"\nThe answer was saved to: {RESULTS_FILE}\n")

        except Exception as error:
            print(f"\nError: {error}\n")
