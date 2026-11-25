**Student Name:** Ravindu Rajapaksha  
**Student ID:** 10965292  
**Module:** PUSL3205 – Large Language Models and Generative AI

# University AI Assistant – Multiple PDF RAG System

This project implements the main practical task in **PUSL 3205 – Lab Sheet 5**. It extends a basic RAG application so that it can read multiple PDF documents and allow users to upload their own PDFs.

The application uses Python, LangChain, Ollama, ChromaDB, PyMuPDF, and Streamlit. It runs locally on your computer.

## 1. What the application does

1. Accepts multiple PDF documents.
2. Extracts text and page numbers from each PDF.
3. Splits long text into smaller overlapping chunks.
4. Converts text chunks into embeddings with Qwen3 Embedding.
5. Stores embeddings in a local ChromaDB vector database.
6. Searches for relevant content when a user asks a question.
7. Sends the retrieved content to Llama 3.2 3B through Ollama.
8. Displays an answer and the source PDF/page numbers.
9. Appends every successful answer to `Results.txt`.

The application answers from the indexed PDFs. It is instructed to say when the answer is not available in the uploaded documents.

## 2. Project folder structure

```text
University_RAG_Assistant/
│
├── app.py                 # Streamlit user interface
├── config.py              # Model names and project settings
├── ingest.py              # Reads PDFs and creates the ChromaDB index
├── rag_pipeline.py        # Retrieves text and generates answers
├── requirements.txt       # Python libraries
├── .env.example           # Optional model and RAG settings
├── Results.txt            # Automatically saved questions and answers
├── README.md              # Setup and usage instructions
│
├── data/
│   └── pdfs/              # Put PDF files here, or upload in the app
│
└── chroma_db/             # Created automatically after indexing PDFs
```

## 3. Install the required software

### Step 1 – Install Python

Install **Python 3.12**. During installation, enable **Add Python to PATH**. Open PowerShell and check the version:

```powershell
py -3.12 --version
```

The command should display Python 3.12.x.

### Step 2 – Install Ollama

Download and install Ollama for Windows from:

https://ollama.com/download

Ollama provides the local LLM and embedding model used by this project. After installation, open PowerShell and check:

```powershell
ollama --version
```

### Step 3 – Download the LLM

Run this command in PowerShell:

```powershell
ollama pull llama3.2:3b
```

This downloads the Llama 3.2 3B language model.

### Step 4 – Download the embedding model

Run:

```powershell
ollama pull qwen3-embedding:0.6b
```

This downloads the Qwen3 Embedding 0.6B model. It converts document text and user questions into vectors for similarity search.

### Step 5 – Check the downloaded models

Run:

```powershell
ollama list
```

Make sure both `llama3.2:3b` and `qwen3-embedding:0.6b` appear in the list.

Ollama normally runs as a background application on Windows. Check that it is running before starting the Python application. You can also open this address in a browser:

http://localhost:11434

A response indicating that Ollama is running means the local service is available.

## 4. Set up the Python project

### Step 6 – Open the project folder in PowerShell

Extract the ZIP file. Open PowerShell and change directory to the extracted project folder. For example:

```powershell
cd "$HOME\Downloads\University_RAG_Assistant"
```

Use the actual folder location on your computer if it is different.

### Step 7 – Create a virtual environment

```powershell
py -3.12 -m venv rag_env
```

### Step 8 – Activate the virtual environment

```powershell
.\rag_env\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this command in the same PowerShell window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

When activation works, `(rag_env)` should appear at the beginning of the terminal line.

### Step 9 – Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 10 – Install all Python libraries

```powershell
pip install -r requirements.txt
```

This installs LangChain, LangChain integrations, ChromaDB, Streamlit, PyMuPDF, and the other required packages.

### Step 11 – Check ChromaDB

```powershell
python -c "import chromadb; print('ChromaDB installed successfully')"
```

The output should be:

```text
ChromaDB installed successfully
```

### Step 12 – Save the installed dependency versions

The lab sheet asks you to save the installed libraries. Run:

```powershell
pip freeze > requirements-lock.txt
```

This creates a file containing the exact versions installed in your virtual environment. It keeps the starter `requirements.txt` unchanged.

### Step 13 – Optional: create your own settings file

The project uses the model names from the lab sheet by default. If you need to change them, copy `.env.example` and rename the copy to `.env`.

You do not need to edit `.env` for the normal setup.

## 5. Add PDF documents

There are two ways to add documents. Choose either method.

### Method A – Upload PDFs through the application (recommended)

You can upload several PDFs directly from the Streamlit app. The app saves them in `data/pdfs/` and builds the knowledge base when you click the indexing button. You do not need to run `python ingest.py` separately for this method.

### Method B – Copy PDFs into the project folder

Copy your PDF documents into:

```text
data/pdfs/
```

For example:

```text
data/pdfs/Student_Handbook.pdf
data/pdfs/Computer_Science_Programme.pdf
data/pdfs/Examination_Guide.pdf
```

If you use this method, follow Step 13 below to build the knowledge base.

## 6. Build the knowledge base

### Step 14 – Index PDFs copied into the folder (Method B only)

Make sure the virtual environment is active and Ollama is running. In the project folder, run:

```powershell
python ingest.py
```

The script will:

1. Find all PDF files in `data/pdfs/`.
2. Read the text page by page.
3. Split the text into chunks.
4. Create embeddings using `qwen3-embedding:0.6b`.
5. Save the vectors in the `chroma_db/` folder.

The terminal should display the number of PDFs, pages, and text chunks processed. The `chroma_db/` folder is created automatically.

Whenever you add or replace PDF files using Method B, run `python ingest.py` again. The script rebuilds the index using all PDFs currently in `data/pdfs/`, so it does not intentionally add duplicate chunks from previous indexing runs.

**Important:** When using Method A, the Streamlit app performs the indexing for you after you click **Save PDFs and Build Knowledge Base**.

## 7. Run the application

### Method A – Start the Streamlit chat application (recommended)

Run:

```powershell
python -m streamlit run app.py
```

Streamlit will show a local URL, usually:

```text
http://localhost:8501
```

Open that address in your browser.

### Step 15 – Upload multiple PDFs

1. Open the **PDF Document Manager** in the left sidebar.
2. Click **Choose PDF documents**.
3. Select one or more PDF files.
4. Click **Save PDFs and Build Knowledge Base**.
5. Wait until the message **The knowledge base is ready** appears.

The application saves uploaded files in `data/pdfs/` and indexes all PDFs in that folder together. Previously saved PDFs are kept when you upload additional files.

If a PDF with the same filename is uploaded again, it replaces the saved file with that name and the index is rebuilt.

### Step 16 – Ask questions

1. Type a question in the chat box at the bottom of the page.
2. Press Enter.
3. The application searches the ChromaDB database.
4. Llama 3.2 generates an answer from the retrieved text.
5. The answer and source document pages are displayed.

Example questions:

```text
What are the main subjects in the Computer Science degree programme?

What are the admission requirements mentioned in the handbook?

Explain the examination rules in the uploaded documents.

Which document describes the programme structure?
```

Use questions that can be answered from the PDFs you uploaded. The example questions above will only return useful answers when the relevant information exists in your documents.

## 8. Results.txt file

The project includes a `Results.txt` file. Whenever the application generates an answer, it automatically appends:

- Date and time
- User question
- Generated answer
- Source PDF filename(s) and page number(s)

The file is saved in the main project folder:

```text
University_RAG_Assistant/Results.txt
```

You can open it using Notepad. You can also download the current file using **Download Results.txt** in the sidebar.

The file will initially say that no questions have been answered. It will contain actual results after you ask questions in the running application.

## 9. Run the RAG pipeline in the terminal (optional)

After indexing the PDFs, you can also test the system without Streamlit:

```powershell
python rag_pipeline.py
```

Type a question when prompted. Type `exit` to stop. Terminal answers are also saved to `Results.txt`.

## 10. Important code settings

The main settings are in `config.py`:

| Setting | Default | Purpose |
|---|---:|---|
| `CHAT_MODEL` | `llama3.2:3b` | Generates the final answer |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Converts text into vectors |
| `CHUNK_SIZE` | `800` | Maximum target chunk size |
| `CHUNK_OVERLAP` | `120` | Shared text between nearby chunks |
| `TOP_K` | `4` | Number of matching chunks retrieved |

These values are starting settings for the practical. They can be adjusted for experiments.

## 11. Troubleshooting

### Problem: `ollama` is not recognized

Ollama may not be installed correctly or may not be available in PATH. Reinstall Ollama, reopen PowerShell, and run `ollama --version` again.

### Problem: Cannot connect to Ollama

Make sure the Ollama application is running. Check `http://localhost:11434` in a browser. Then retry the command or restart the application.

### Problem: Model not found

Run both model download commands again:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

### Problem: No PDF files were found

Upload PDFs through the app or copy them into `data/pdfs/`. Then build the knowledge base again.

### Problem: The application says that the answer is not in the documents

Check that the uploaded PDFs contain selectable text and that the relevant information is actually present. Scanned image-only PDFs may need OCR, which is not included in this basic implementation.

### Problem: A Python package is missing

Activate the virtual environment and run:

```powershell
pip install -r requirements.txt
```

## 12. Expected practical output

At the end, you should have:

- A working Streamlit University AI Assistant.
- Support for multiple PDF documents.
- A PDF upload option for users.
- A local ChromaDB knowledge base.
- Answers generated by the local Ollama LLM.
- Source PDF names and page numbers shown with answers.
- A `Results.txt` file containing the questions, answers, timestamps, and source pages.

## 13. Architecture overview

```text
User uploads multiple PDF files
             |
             v
       PDF Document Folder
             |
             v
        PyMuPDF Loader
             |
             v
       Text Splitter
             |
             v
   Qwen3 Embedding Model
             |
             v
          ChromaDB
             ^
             |
User Question -> Question Embedding
             |
             v
      Similarity Search
             |
             v
     Retrieved PDF Chunks
             |
             v
      Llama 3.2 3B (Ollama)
             |
             v
       Answer + Sources
             |
             v
        Streamlit UI
             |
             v
         Results.txt
```

**Note:** The group activity on pages 5–6 of the lab sheet asks groups to investigate more advanced RAG architectures. This project implements the main multiple-PDF upload task. It does not claim to implement BM25 hybrid retrieval, reranking, hierarchical RAG, corrective RAG, knowledge graphs, or multilingual RAG.
