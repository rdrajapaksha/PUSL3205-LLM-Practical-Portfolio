**Student Name:** Ravindu Rajapaksha  
**Student ID:** 10965292  
**Module:** PUSL3205 – Large Language Models and Generative AI

# PUSL 3205 - Lab Sheet 6
## Building a Tool-Using AI Agent with Ollama

This project follows the order of the 12-page lab sheet. Each Python practical is in a separate file. Code comments and prompts are written in English.

## Project contents

```text
Lab_Sheet_6_Tool_Using_AI_Agent/
|-- src/
|   |-- part_a_calculator_agent.py       # Part A: calculator agent
|   |-- part_a_multiple_tools_agent.py   # Part A extension: six tools
|   |-- part_b_memory_agent.py           # Part B: SQLite memory
|   |-- part_c_rag_agent.py              # Part C: university RAG
|   |-- part_d_google_calendar.py        # Part D: Google Calendar API
|   |-- part_f_university_assistant.py   # Final exercise: university assistant
|   |-- agent_core.py                    # Shared LangChain tool loop
|   |-- google_services.py               # Google API helper functions
|   |-- memory_store.py                  # SQLite memory functions
|   |-- rag_store.py                     # Chroma document index and search
|   `-- safe_calculator.py               # Safe arithmetic evaluator
|-- data/                                # Add your university PDFs/TXT/MD files here
|-- n8n/                                 # Docker scripts and importable starter workflow
|-- google/                              # Google API setup guide
|-- output/                              # Generated test output files
|-- requirements.txt
|-- .env.example
`-- install_windows.ps1
```

## 1. Requirements

- Windows 10/11 is recommended for the Notepad desktop automation task.
- Python 3.11 or newer is recommended.
- Ollama installed and running on the computer.
- The model required by the sheet: `llama3.2:3b`.
- Docker Desktop is required only for Part E (n8n).
- A Google account is required for Part D and the Google Workspace functions in the final exercise.

## 2. Install Ollama models

Open PowerShell and run:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

`llama3.2:3b` is the chat model. `nomic-embed-text` is used only to create local document embeddings for RAG. Keep Ollama running while using the Python agents.

Check the Ollama API:

```powershell
ollama run llama3.2:3b
```

Type `/bye` to leave the Ollama prompt.

## 3. Install Python packages

Open PowerShell in this project folder. If Windows blocks local scripts, run this once in the current PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then run:

```powershell
.\install_windows.ps1
```

The script creates `.venv`, installs `requirements.txt`, copies `.env.example` to `.env`, and creates the working folders.

If you prefer manual setup:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `LAB_WORKSPACE_DIR` to the directory you want the file tools to use. To follow the exact lab examples, set it to:

```text
LAB_WORKSPACE_DIR=D:\MSC AI
```

Create that folder before running the file tools. For a different drive or folder, use its real path. File Search and File Creation are restricted to this configured workspace.

## 4. Run the practicals in order

Run each command from the project root. You can use the `.ps1` launcher or the Python command shown.

### Part A - Calculator Agent

```powershell
.\run_part_a_calculator_agent.ps1
```

or:

```powershell
.\.venv\Scripts\python.exe -m src.part_a_calculator_agent
```

Test:

```text
Calculate 25 * 4
What is 125 divided by 5?
```

Expected calculation results: `100` and `25`. On Windows, the tool also opens the Calculator app and types the expression. If the Calculator window cannot be focused, the Python result is still returned and no text is sent to another window.

### Part A extension - Multiple Tools

```powershell
.\run_part_a_multiple_tools_agent.ps1
```

Test all six lab requests:

```text
Calculate 25 * 4
What is the date today?
Open Notepad and write Hello Students
Find all PDF files in D:\MSC AI
Create a file called test.txt in D:\MSC AI with Hello World
Show my computer specifications
```

The directory in the last two file requests must match `LAB_WORKSPACE_DIR` in `.env`. The agent asks for confirmation before writing a text file. Notepad automation works on Windows and may require the desktop to be unlocked and available.

### Part B - Memory with SQLite

```powershell
.\run_part_b_memory_agent.ps1
```

Test in the same session:

```text
My name is Alex.
What is my name?
I study Data Science.
What do I study?
```

The explicit facts are saved to `storage/memory.sqlite3`. Run the program again and ask `What is my name?` to test long-term storage across sessions. The sample saves a small set of clearly stated facts; it is not a general-purpose automatic memory extractor.

### Part C - RAG-powered Agent

1. Put your actual university handbook/course guide PDF, TXT or MD files in `data/`.
2. Remove `university_handbook_sample.md` when using only official material. It is demonstration text, not official university content.
3. Pull the embedding model:

```powershell
ollama pull nomic-embed-text
```

4. Run:

```powershell
.\run_part_c_rag_agent.ps1
```

Test:

```text
What are the main topics covered in the handbook?
Find the section about assessment rules.
```

The first run creates a local Chroma index in `storage/chroma`. When source documents change, the index is rebuilt. Supported source files are PDF, TXT and Markdown. For scanned/image-only PDFs, text extraction may return no content; use a text-based PDF or provide an accessible text version.

### Part D - Google Calendar

Follow `google/GOOGLE_SETUP.md` first. Enable the Google Calendar API and put your downloaded Desktop OAuth JSON in the project root with the name `credentials.json`.

Run:

```powershell
.\run_part_d_google_calendar.ps1
```

Choose option 1 to list today's events or option 2 to create an event. Event creation requires typing `YES` in the terminal. The OAuth token is saved locally as `token_calendar.json`.

### Part E - n8n

1. Install and start Docker Desktop.
2. In PowerShell, run:

```powershell
.\n8n\start_n8n.ps1
```

3. Open `http://localhost:5678/` and create the n8n owner account.
4. Import `n8n/workflow_01_local_ollama_agent.json`.
5. Configure Ollama credentials and select `llama3.2:3b`.
6. Follow `n8n/N8N_SETUP.md` to connect Google Calendar and build the final Google Workspace workflow.

To stop n8n without deleting its saved data:

```powershell
.\n8n\stop_n8n.ps1
```

### Final Exercise - Intelligent University Assistant

Follow the Google setup guide and set `GOOGLE_SHEET_ID` in `.env`. Put official university documents in `data/`, then run:

```powershell
.\run_part_f_university_assistant.ps1
```

The assistant provides tools for:

- University RAG search
- SQLite memory search
- Calculator
- Google Calendar event listing and availability checks
- Calendar event creation
- Google Sheets student-record reading and updating
- Google Docs creation
- Gmail notifications

All external write actions (calendar creation, Sheets update, Docs creation and Gmail sending) require the terminal user to type `YES`. Read-only operations do not require that approval. Do not use real student personal data for testing; use dummy records unless your lecturer has explicitly authorized the data and access.

## 5. Sample Google Sheets layout

Create a Google Sheet with a tab named `Students`, and a header row like this:

| Student ID | Student Name | Degree | Email | Status |
|---|---|---|---|---|
| DEMO001 | Test Student | Data Science | student@example.com | Active |

Set `GOOGLE_SHEET_ID` to the long ID between `/d/` and `/edit` in the spreadsheet URL. Example range: `Students!A1:E10`.

## 6. Troubleshooting

**`ollama list` does not show the model**

Run `ollama pull llama3.2:3b`, then check `ollama list` again.

**Connection refused at localhost:11434**

Start Ollama from Windows and retry. The Python scripts use `http://localhost:11434` by default.

**The model replies but does not call a tool**

Make sure the latest Ollama version is installed and the requested model is pulled. Tool selection can vary with prompt wording and model behavior. Try a direct instruction such as `Use the calculator tool to calculate 25 * 4`. Ollama lists Llama 3.2 among its models with tool support, but tool selection is still model-dependent.

**RAG embedding error**

Run `ollama pull nomic-embed-text` and check `OLLAMA_EMBEDDING_MODEL` in `.env`.

**Google `access_denied` or API not enabled**

Check the correct Google Cloud project, enable the API, configure OAuth consent, add your account as a test user when the app is in Testing mode, and authorize again. If scopes changed, delete the relevant local token JSON and rerun the script to authorize again.

**Google Sheet cannot be found**

Check `GOOGLE_SHEET_ID`, tab name, and range. Make sure the authorized Google account can access the spreadsheet.

**Docker cannot connect**

Start Docker Desktop and wait until its engine is ready. n8n uses `host.docker.internal` to reach Ollama running on Windows.

## 7. Important notes

- Never put Google credentials, OAuth token files, passwords or private student records in the ZIP or submit them publicly.
- `credentials.json`, `.env`, token files, SQLite data and the Chroma database are excluded from the ZIP through `.gitignore`.
- The code is a practical teaching implementation. Google credentials, actual university source documents, OAuth consent and external account permissions must be configured on your computer.
- The n8n JSON is a starter workflow for the local Ollama AI Agent with memory. Google nodes are added and authorized in the n8n interface using the steps in `n8n/N8N_SETUP.md`; personal Google credentials cannot be pre-filled in a project ZIP.


## 8. Official documentation

- Ollama model library: https://ollama.com/library/llama3.2
- Ollama tool support: https://ollama.com/blog/tool-support
- LangChain ChatOllama reference: https://reference.langchain.com/python/langchain-ollama/chat_models/ChatOllama
- Google Calendar Python quickstart: https://developers.google.com/workspace/calendar/api/quickstart/python
- n8n documentation: https://docs.n8n.io/
