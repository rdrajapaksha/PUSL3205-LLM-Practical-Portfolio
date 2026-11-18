# Part E - n8n Setup and Final University Assistant Workflow

## 1. Start n8n locally

Start Docker Desktop, then run `start_n8n.ps1` from the project root. Open:

```text
http://localhost:5678/
```

The container uses the `n8n_data` Docker volume, so stopping the container does not remove workflow data.

## 2. Import the local Ollama starter workflow

1. In n8n, open **Workflows**.
2. Choose **Import from File**.
3. Select `workflow_01_local_ollama_agent.json`.
4. Open the **Ollama Chat Model** node.
5. Create an Ollama credential. Use this Base URL:

```text
http://host.docker.internal:11434
```

6. Select model `llama3.2:3b` in the Ollama Chat Model node.
7. Ensure the Ollama Chat Model is connected to the AI Agent's Language Model input.
8. Ensure Simple Memory is connected to the AI Agent's Memory input.
9. Save and open the chat panel. Test `Hello` and `What did I ask you earlier?`.

The Ollama credential is configured in n8n, not in the workflow file. Do not use `localhost:11434` from inside the Docker container; use `host.docker.internal` to reach Ollama on Windows.

## 3. Add Google Calendar tools

1. Create a Google Calendar OAuth2 credential in n8n using the Google Cloud OAuth setup described in `../google/GOOGLE_SETUP.md`.
2. From the AI Agent's **Tool** connection, add a Google Calendar action for **Get Many Events**.
3. Configure it to read the primary calendar and return events for the requested date range.
4. Add another Google Calendar action for **Create Event**.
5. Map the event title, start, end and description from the AI Agent's input.
6. Configure the Create Event action so that the user must approve the proposed event before the write action runs. Use n8n's human-in-the-loop/approval flow supported by your installed version, or route the request through a Wait/approval step.

Test: `Show my calendar events for today.` Then test event creation with a test event only.

## 4. Add University RAG

Use your Lab Sheet 5 RAG pipeline or build a document retrieval branch in n8n:

1. Load the approved university handbook PDF/document files.
2. Split documents into chunks.
3. Use **Embeddings Ollama** with `nomic-embed-text`.
4. Store the chunks in a supported vector store, such as the n8n Simple Vector Store or Chroma Vector Store.
5. Connect the vector-store retriever as a question-answering tool to the AI Agent.
6. Tell the AI Agent to use retrieved handbook passages for university policy and module questions, and to say when the handbook does not contain an answer.

Do not use the sample Markdown file as an official university source.

## 5. Add Google Sheets tools

1. Create a Google Sheets OAuth2 credential in n8n.
2. Add a Google Sheets read/get-rows action as an AI tool.
3. Add a separate Google Sheets update action as an AI tool.
4. Restrict the spreadsheet to a dummy student-record sheet while testing.
5. Require a human approval before the update action.

Suggested columns: `Student ID`, `Student Name`, `Degree`, `Email`, `Status`.

## 6. Add Google Docs and Gmail tools

1. Add a Google Docs action to create a document from a user-approved title and content.
2. Add a Gmail action to send a notification email.
3. Connect both as AI Agent tools (or through a Call n8n Workflow Tool if your chosen node/action is not directly available as an AI tool in your n8n version).
4. Require explicit human approval before creating the document or sending the email.
5. Use your own email address and dummy data for the tests.

## 7. Suggested System Message

```text
You are an Intelligent University Assistant.
Answer university questions using the university handbook retrieval tool.
Use Google Calendar to check events and availability.
Propose calendar events and wait for user approval before creating them.
Use Google Sheets only to read or update authorized student records.
Use Google Docs to create requested documents after approval.
Use Gmail to send requested notifications after approval.
Use conversation memory to maintain context.
Never invent student records, dates, module names or university rules.
Ask for missing details before using a tool.
```

## 8. End-to-end test prompts

- `What are the main subjects in the degree programme?`
- `Show my calendar events for today.`
- `Find a free 30-minute slot tomorrow between 9 AM and 1 PM.`
- `Propose a meeting with my lecturer tomorrow at 10 AM.`
- `Read the first five student records from the Students sheet.`
- `Update the status in Students!E2 to Active.`
- `Create a document titled Meeting Notes with these points: ...`
- `Send a test notification to my own email address.`

Confirm any write operation before it executes. For the calendar availability test, provide a precise date and timezone.

## 9. Notes about workflow imports

The included JSON is a working starter layout for Chat Trigger + AI Agent + Ollama Chat Model + Simple Memory. It deliberately does not contain personal Google credentials, calendar IDs, spreadsheet IDs or email addresses. Add the Google nodes and OAuth credentials in your n8n instance. Exact node fields can vary slightly between n8n releases, so save and test each Google node individually before connecting it to the AI Agent.
