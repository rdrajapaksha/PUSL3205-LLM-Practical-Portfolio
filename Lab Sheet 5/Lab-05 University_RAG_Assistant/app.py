"""Streamlit interface for uploading PDFs and chatting with the RAG system."""

from pathlib import Path

import streamlit as st

from config import PDF_DIR, RESULTS_FILE
from ingest import ingest_pdfs
from rag_pipeline import answer_question


st.set_page_config(
    page_title="University AI Assistant",
    page_icon="📚",
    layout="centered",
)

st.title("📚 University AI Assistant")
st.caption("Ask questions and get answers from your uploaded university PDF documents.")

# Keep chat messages while the Streamlit app is open.
if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("PDF Document Manager")
    st.write("Upload one or more PDF files. The app will index all saved PDFs together.")

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=100,
        help="You can select multiple PDF documents at the same time.",
    )

    if st.button("Save PDFs and Build Knowledge Base", type="primary", width="stretch"):
        try:
            saved_count = 0

            # Save uploaded files using safe filenames.
            for uploaded_file in uploaded_files or []:
                safe_name = Path(uploaded_file.name.replace("\\", "/")).name

                if not safe_name.lower().endswith(".pdf"):
                    st.warning(f"Skipped a non-PDF file: {safe_name}")
                    continue

                file_bytes = uploaded_file.getvalue()
                if not file_bytes.startswith(b"%PDF-"):
                    st.warning(f"This file does not look like a valid PDF: {safe_name}")
                    continue

                output_path = PDF_DIR / safe_name
                output_path.write_bytes(file_bytes)
                saved_count += 1

            # Index every PDF already saved in the PDF folder.
            with st.spinner("Reading PDFs and creating the knowledge base..."):
                result = ingest_pdfs()

            st.success("The knowledge base is ready.")
            if saved_count:
                st.write(f"New or replaced PDFs saved: {saved_count}")
            st.write(f"PDF files indexed: {result['pdf_count']}")
            st.write(f"Pages read: {result['page_count']}")
            st.write(f"Text chunks created: {result['chunk_count']}")

            if result["skipped_files"]:
                st.warning("Some PDFs could not be read:")
                for message in result["skipped_files"]:
                    st.write(f"- {message}")

        except Exception as error:
            st.error(f"Could not build the knowledge base: {error}")

    # Show the PDFs currently stored on this computer.
    saved_pdfs = sorted(PDF_DIR.glob("*.pdf"))
    st.divider()
    st.subheader("Saved PDF Files")

    if saved_pdfs:
        for pdf_path in saved_pdfs:
            st.write(f"📄 {pdf_path.name}")
    else:
        st.info("No PDFs have been saved yet.")


# Show existing conversation messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View source documents"):
                for source in message["sources"]:
                    st.write(f"- {source}")

# The chat input accepts questions after the PDFs have been indexed.
user_question = st.chat_input("Ask a question about your PDF documents...")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents and preparing an answer..."):
                answer, sources = answer_question(user_question)

            st.markdown(answer)
            if sources:
                with st.expander("View source documents"):
                    for source in sources:
                        st.write(f"- {source}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
            st.caption("Saved automatically to Results.txt")

        except Exception as error:
            error_message = f"I could not answer this question. Error: {error}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "sources": []}
            )


# Offer the latest Results.txt file after the current question has been processed.
st.divider()
st.subheader("Saved Results")
if RESULTS_FILE.exists():
    st.download_button(
        "Download Results.txt",
        data=RESULTS_FILE.read_text(encoding="utf-8"),
        file_name="Results.txt",
        mime="text/plain",
        width="stretch",
    )
else:
    st.caption("Results.txt will be created when the first question is answered.")
