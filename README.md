**Student Name:** Ravindu Rajapaksha  
**Student ID:** 10965292  
**Module:** PUSL3205 – Large Language Models and Generative AI

PUSL 3205 – Large Language Models and Generative AI

Practical Laboratory Exercises

Lab Sheet 01 – Sentiment Analysis Using Traditional Machine Learning

Description

This practical introduces the fundamental concepts of Natural Language Processing (NLP) and Traditional Machine Learning through a sentiment analysis application. The main objective is to process textual data and classify sentences or reviews into positive and negative sentiment categories.

It covers essential text preprocessing techniques, including converting text into lowercase, removing unnecessary characters and punctuation, and handling extra whitespace. The practical also explores Bag of Words (BOW) and TF-IDF techniques to convert textual data into numerical representations suitable for Machine Learning algorithms.

Classification models are trained and evaluated using standard performance metrics. Finally, the trained model is tested with new sentences to predict their sentiment.

Objective

To understand basic NLP operations, perform text preprocessing, extract meaningful features from text, and build a Machine Learning model for sentiment classification.

Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* Matplotlib
* Seaborn

Dataset

UCI Sentiment Labelled Sentences Dataset:

https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences

Tasks Implemented

* Downloaded and loaded the sentiment dataset.
* Performed text preprocessing.
* Converted text into lowercase.
* Removed unnecessary characters and punctuation.
* Removed extra whitespace.
* Created a cleaned-text column.
* Compared original and preprocessed text.
* Explored positive and negative reviews.
* Identified frequently occurring words.
* Split the dataset into training and testing sets.
* Created Bag of Words (BOW) representations.
* Applied TF-IDF feature extraction.
* Trained Machine Learning classification models.
* Evaluated model performance.
* Tested the trained model using new sentences.

Output

* Original and cleaned text comparisons.
* Positive and negative sentiment examples.
* Frequently occurring words.
* Numerical text representations.
* Trained sentiment classification model.
* Accuracy, Precision, Recall, and F1-Score results.
* Sentiment predictions for new sentences.

Learning Outcomes

* Understanding fundamental NLP concepts.
* Performing text cleaning and preprocessing.
* Converting textual data into numerical features.
* Applying traditional Machine Learning algorithms.
* Evaluating classification model performance.

⸻

Lab Sheet 02 – AI in Everyday Challenges

Description

This practical explores how Large Language Models (LLMs) can be applied to identify and solve common challenges faced by university students. The main objective is to use Generative AI as a product-development partner to generate creative ideas and design practical solutions for real-world problems.

Students investigate different everyday challenges and use LLMs to brainstorm innovative product concepts, identify target users, define key features, and develop visual prototypes or mock-ups.

This activity demonstrates how Artificial Intelligence can support creative thinking, problem-solving, product ideation, and early-stage product development.

Objective

To understand the practical applications of LLMs in real-world problem-solving and explore how Generative AI can assist in developing innovative product ideas.

Technologies Used

* Large Language Models (LLMs)
* Generative AI
* Prompt Engineering
* AI-Based Product Ideation Tools
* Visual Prototyping Tools

Challenges Explored

1. The Forgetful Student: Developing a solution to help students remember and manage important daily belongings.
2. The Distracted Student: Designing a product that helps students maintain concentration and reduce distractions while studying.
3. The Food Waster: Creating a solution to reduce unnecessary food waste and manage leftover food.
4. The Dehydrated Student: Developing a product that encourages students to maintain better drinking habits.
5. The Busy Student: Designing a solution to organize schedules, assignments, activities, and deadlines.
6. The Plastic Problem: Developing a product that encourages students to reduce single-use plastic consumption.
7. The Overloaded Student: Creating a solution to organize and simplify the items students carry every day.
8. The Budget-Challenged Student: Designing a product that helps students monitor expenses and manage their budgets.

Tasks Implemented

* Identified a real-world student problem.
* Used LLMs to brainstorm potential solutions.
* Developed an innovative product concept.
* Created a suitable product name.
* Identified the target audience.
* Defined the main product features.
* Designed a visual prototype or mock-up.
* Explained how Generative AI supported the development process.

Output

* Innovative product concepts.
* Product names and descriptions.
* Target user identification.
* Proposed product features.
* Visual prototypes or mock-ups.
* Short group presentations explaining the problem, proposed solution, and use of LLMs.

Learning Outcomes

* Understanding real-world applications of Generative AI.
* Developing effective prompts for LLMs.
* Applying AI to creative problem-solving.
* Generating and evaluating product ideas.
* Understanding how AI supports product development.

⸻

Lab Sheet 03 – Developing a Tiny Transformer Language Model

Description

This practical focuses on understanding the internal architecture and working principles of Transformer-based language models through the development of a small language model.

The TinyStories dataset is used to prepare training data and explore how language models learn patterns from textual information. The implementation covers tokenization, input and target sequence preparation, token embeddings, positional embeddings, masked multi-head self-attention, feed-forward networks, residual connections, and layer normalization.

The model is trained using next-token prediction with Cross-Entropy Loss and backpropagation. Training and validation performance are monitored using loss curves, while validation loss and perplexity are used to evaluate the model.

Finally, the trained Transformer generates new stories based on user-provided prompts, providing practical experience with the fundamental mechanisms behind modern language models.

Objective

To understand Transformer architecture and implement a small language model capable of learning textual patterns and generating new text.

Technologies Used

* Python
* PyTorch
* Hugging Face Datasets
* TinyStories Dataset
* Matplotlib
* Transformer Architecture

Dataset

TinyStories – Hugging Face:

https://huggingface.co/datasets/roneneldan/TinyStories

Tasks Implemented

* Loaded and explored the TinyStories dataset.
* Selected a subset of stories for training.
* Performed character-level tokenization or tokenizer-based preprocessing.
* Created input and target sequences.
* Implemented token embeddings.
* Implemented positional embeddings.
* Developed masked multi-head self-attention.
* Implemented feed-forward layers.
* Added residual connections and layer normalization.
* Initialized model parameters.
* Configured the loss function and optimizer.
* Trained the Transformer using next-token prediction.
* Applied backpropagation and parameter updates.
* Monitored training and validation loss.
* Evaluated validation loss and perplexity.
* Generated stories using starting prompts.
* Experimented with Transformer layers, attention heads, and training epochs.
* Saved trained model parameters and configuration.

Output

* Sample stories from the TinyStories dataset.
* Tokenized training sequences.
* Transformer model architecture.
* Training and validation loss graphs.
* Validation loss and perplexity values.
* Generated stories using text prompts.
* Saved model parameters and configuration.

Learning Outcomes

* Understanding the internal structure of Transformers.
* Understanding token and positional embeddings.
* Learning how self-attention mechanisms work.
* Implementing next-token prediction.
* Training a small language model.
* Evaluating language models using loss and perplexity.
* Understanding the fundamentals of text generation.

⸻

Lab Sheet 04 – Fine-Tuning an LLM Using LoRA/QLoRA

Description

This practical introduces Large Language Model fine-tuning techniques, focusing on adapting pre-trained instruction-tuned language models to specific application domains.

It explores Parameter-Efficient Fine-Tuning (PEFT) methods, particularly Low-Rank Adaptation (LoRA) and Quantized Low-Rank Adaptation (QLoRA). These approaches help reduce the number of trainable parameters and memory requirements compared with traditional full-model fine-tuning.

The practical uses Hugging Face libraries to configure and execute the fine-tuning process. A small domain-specific question-and-answer dataset is prepared and used to train the selected language model through supervised fine-tuning.

The original and fine-tuned models are then evaluated using the same questions, including unseen questions that were not included in the training dataset. This practical demonstrates how fine-tuning can adapt an existing LLM to provide more relevant responses within a selected domain.

Objective

To understand and implement LoRA/QLoRA-based fine-tuning techniques and evaluate the performance of a domain-adapted language model.

Technologies Used

* Python
* Hugging Face Transformers
* Hugging Face Datasets
* PEFT
* TRL
* Accelerate
* BitsAndBytes
* GPU / CUDA (where available)

Models Explored

* Qwen/Qwen2.5-0.5B-Instruct
* HuggingFaceTB/SmolLM2-360M-Instruct

Tasks Implemented

* Installed the required Python libraries.
* Checked GPU availability and memory.
* Selected a suitable instruction-tuned language model.
* Created a domain-specific dataset with at least 30 question-and-answer pairs.
* Configured LoRA using the PEFT library.
* Explored QLoRA with 4-bit quantization where supported.
* Configured supervised fine-tuning using TRL’s SFTTrainer.
* Fine-tuned the selected language model.
* Tested the original pre-trained model.
* Tested the fine-tuned model using the same questions.
* Included unseen questions in the evaluation.
* Compared the responses generated by both models.

Output

* GPU availability and memory information.
* Custom question-and-answer dataset.
* LoRA/QLoRA configuration.
* Fine-tuned model or adapter files.
* Original model responses.
* Fine-tuned model responses.
* Comparison of model performance.

Learning Outcomes

* Understanding LLM fine-tuning.
* Understanding Parameter-Efficient Fine-Tuning.
* Implementing LoRA and QLoRA.
* Learning the role of quantization.
* Using Hugging Face libraries for fine-tuning.
* Evaluating the impact of fine-tuning on model responses.

⸻

Lab Sheet 05 – Retrieval-Augmented Generation (RAG)

Description

This practical focuses on designing and implementing a Retrieval-Augmented Generation (RAG) system that combines document retrieval with Large Language Model-based answer generation.

The main objective is to develop a university knowledge assistant that can retrieve relevant information from university documents and generate context-based answers to user questions.

The implementation uses Python, LangChain, Ollama, ChromaDB, and local language models, including Llama 3.2 3B and Qwen3 Embedding 0.6B. The workflow includes document loading, text extraction, text chunking, embedding generation, vector storage, semantic retrieval, and response generation using the retrieved context.

The practical also demonstrates running the system locally and interacting with it through a question-answering interface. As an additional task, the application is extended to support multiple PDF documents and user-uploaded PDFs, allowing users to ask questions based on their own documents.

Objective

To understand the RAG architecture and develop a document-based question-answering application using locally hosted LLMs and vector databases.

Technologies Used

* Python
* LangChain
* LangChain Community
* LangChain Ollama
* LangChain Chroma
* Ollama
* Llama 3.2 3B
* Qwen3 Embedding 0.6B
* ChromaDB
* Streamlit
* PyMuPDF
* python-docx
* Sentence Transformers
* Python Virtual Environment

Models Used

LLM: Llama 3.2 3B

Embedding Model: Qwen3 Embedding 0.6B

Tasks Implemented

* Created and configured a Python virtual environment.
* Installed the required Python dependencies.
* Installed Ollama locally.
* Downloaded the Llama 3.2 3B language model.
* Downloaded the Qwen3 Embedding 0.6B model.
* Verified the installed Ollama models.
* Configured and checked ChromaDB.
* Created an ingest.py script for document ingestion.
* Loaded and processed university documents.
* Split documents into smaller text chunks.
* Generated embeddings from document chunks.
* Stored document embeddings in ChromaDB.
* Created a rag_pipeline.py script.
* Implemented semantic retrieval.
* Connected the retriever with the local LLM.
* Generated answers using retrieved document context.
* Built a chat-based university question-answering interface.
* Extended the application to support multiple PDFs.
* Added functionality for users to upload their own PDF documents.

RAG Workflow

1. User submits a question.
2. The system processes the question.
3. Relevant document chunks are retrieved from ChromaDB.
4. Retrieved context is passed to the LLM.
5. The LLM generates a context-based answer.
6. The generated response is displayed to the user.

Output

* Successful installation of local LLM and embedding models.
* ChromaDB installation verification.
* Document ingestion and indexing.
* University document retrieval results.
* Answers to university-related questions.
* Terminal-based RAG question-answering interface.
* Streamlit-based University AI Assistant interface.
* Multiple PDF document processing functionality.

Learning Outcomes

* Understanding Retrieval-Augmented Generation.
* Implementing document ingestion pipelines.
* Learning text chunking and embedding generation.
* Working with vector databases.
* Implementing semantic search.
* Integrating local LLMs with external knowledge sources.
* Developing document-based AI applications.

⸻

Lab Sheet 06 – Enhancing RAG Architectures

Description

This practical investigates advanced Retrieval-Augmented Generation architectures to overcome the limitations of basic RAG implementations.

The existing university knowledge assistant uses fixed-size text chunking, dense vector retrieval, and top-k similarity search. However, these methods may not always provide accurate and relevant results when handling complex questions, lengthy academic documents, exact terminology, and information distributed across multiple sources.

The practical explores several advanced approaches, including Hybrid Retrieval and Reranking, Context-Aware and Hierarchical RAG, Corrective and Evidence-Verified RAG, Knowledge Graph RAG, and Multilingual University RAG.

Each approach focuses on improving different aspects of information retrieval, contextual understanding, and answer reliability. The proposed solutions are intended to be compared against the baseline RAG system using suitable retrieval and answer-quality evaluation metrics.

Objective

To investigate, design, implement, and evaluate advanced RAG techniques that improve retrieval quality, answer accuracy, and the reliability of document-grounded AI applications.

Technologies and Concepts

* Python
* LangChain
* Vector Databases
* BM25
* Semantic Search
* Reranking Models
* Knowledge Graphs
* Multilingual Embeddings
* Retrieval Evaluation Metrics

Advanced RAG Approaches

1. Hybrid Retrieval and Reranking

Combines BM25 keyword-based retrieval with vector-based retrieval to improve the identification of relevant document sections. Rank fusion and reranking techniques are used to improve the ordering of retrieved results.

Evaluation metrics:

* Recall@5
* Mean Reciprocal Rank (MRR)
* Answer Correctness
* Latency

2. Context-Aware / Hierarchical RAG

Investigates different document chunking strategies to improve retrieval from lengthy academic documents.

Methods explored:

* Fixed-Size Chunking
* Section-Based Chunking
* Parent-Child Retrieval

3. Corrective and Evidence-Verified RAG

Introduces retrieval-quality checking and retry mechanisms to identify insufficient or irrelevant retrieved information. The approach aims to reduce unsupported answers and improve abstention accuracy.

4. Knowledge Graph RAG

Uses relationships between university-related entities such as degree programmes, modules, prerequisites, and departments to support complex multi-hop academic questions.

5. Multilingual University RAG

Explores multilingual question answering using English, Sinhala, and Tamil questions against university documents.

Methods explored:

* Multilingual Embeddings
* Query Translation
* Cross-Lingual Retrieval

Tasks and Expected Deliverables

* Investigate limitations of the baseline RAG architecture.
* Select and design an advanced RAG approach.
* Develop a proposed architecture diagram.
* Implement the enhanced RAG application.
* Prepare an evaluation dataset containing questions, reference answers, and supporting documents.
* Compare the baseline and proposed approaches.
* Evaluate retrieval quality and answer reliability.
* Analyse computational cost and system complexity.
* Prepare a technical report.
* Demonstrate the working application.

Output

* Proposed advanced RAG architecture.
* Enhanced RAG application.
* Source code and setup instructions.
* Evaluation dataset.
* Baseline versus proposed approach comparison.
* Experimental results.
* Technical report and live demonstration.

Learning Outcomes

* Understanding limitations of basic RAG systems.
* Exploring advanced retrieval architectures.
* Learning hybrid search and reranking.
* Understanding hierarchical document retrieval.
* Investigating evidence verification.
* Exploring knowledge graph-based retrieval.
* Understanding multilingual and cross-lingual retrieval.
* Evaluating RAG performance through experiments.

Description

This practical focuses on developing intelligent AI Agents that can understand natural-language instructions, select appropriate tools, execute tasks, and generate meaningful responses using a locally hosted Large Language Model.

It begins with a calculator agent that integrates an LLM with an external calculation tool. The implementation is then extended with additional tools for retrieving the current date and time, opening Notepad, searching files, creating text files, and retrieving system information.

The practical further explores AI Agent memory using SQLite, allowing the agent to retrieve previously stored information and maintain conversation context. In addition, a RAG-powered AI Agent is developed by integrating a university knowledge retrieval tool with calculator and memory functionalities.

Google Calendar integration is introduced to retrieve existing events and create new calendar events. Finally, n8n and Docker are used to explore visual workflow automation by connecting a local Ollama model, an AI Agent, memory, and Google Calendar tools.

Overall, this practical demonstrates how LLMs can move beyond simple text generation and interact with external tools to perform useful real-world tasks.

Objective

To understand AI Agent architecture and develop tool-using agents that can perform calculations, manage information, retrieve knowledge, maintain memory, and interact with external applications.

Technologies Used

* Python
* Ollama
* Llama 3.2 3B
* LangChain
* LangChain Ollama
* PyAutoGUI
* PyGetWindow
* SQLite
* Google Calendar API
* OAuth Authentication
* n8n
* Docker

Part A – Building a Calculator Agent

Description

This section introduces the development of a basic tool-using AI Agent that can understand mathematical instructions and perform calculations using an external calculator tool.

The local Llama 3.2 3B model is initialized and connected to a calculator tool. An agent execution loop is implemented to allow the LLM to identify calculation requests and execute the appropriate tool.

Tasks Implemented

* Checked the availability of the Llama 3.2 3B model.
* Installed the required libraries.
* Imported the necessary modules.
* Initialized the local LLM.
* Created a calculator tool.
* Registered the calculator tool with the LLM.
* Implemented the agent execution loop.
* Executed and tested the calculator agent.

Output

The agent receives mathematical requests and performs calculations using the calculator tool. The lab also demonstrates automatically opening the Windows Calculator and performing calculations.

Exercise – Expanding the Agent with Multiple Tools

Description

This exercise extends the basic calculator agent by integrating multiple tools that allow the AI Agent to interact with the local computer environment.

The agent can identify different types of user requests and select the appropriate tool to perform the requested operation.

Tools Integrated

* Date and Time Tool: Retrieves the current date and time.
* Notepad Tool: Opens Windows Notepad and writes user-provided text.
* File Search Tool: Searches for files by name or extension in a specified directory.
* File Creation Tool: Creates text files with user-provided content.
* System Information Tool: Retrieves operating system, processor, and memory information.

Test Cases

No.	User Request	Expected Operation
1	Calculate 25 × 4	Perform calculation
2	What is the date today?	Retrieve current date
3	Open Notepad and write Hello Students	Open Notepad and enter text
4	Find all PDF files in D:\MSC AI	Search for PDF files
5	Create test.txt with Hello World	Create a text file
6	Show my computer specifications	Retrieve system information

Output

The AI Agent identifies the user’s request, selects the relevant tool, executes the operation, and returns the result.

Part B – Giving the AI Agent Memory

Description

This section introduces memory functionality that enables an AI Agent to remember useful information from previous conversations.

A basic AI Agent without memory cannot reliably recall information from earlier interactions. By integrating SQLite, the agent can store and retrieve previously saved user information.

The implementation demonstrates how memory improves conversation continuity and allows the agent to provide more context-aware responses.

Tasks Implemented

* Integrated SQLite for persistent information storage.
* Implemented short-term conversation memory.
* Implemented long-term memory storage.
* Created a Memory Search Tool.
* Integrated the Calculator Tool.
* Enabled the agent to retrieve previously stored information.

Output

The implementation demonstrates:

* Short-Term Memory.
* Long-Term SQLite Memory.
* Working Memory.
* Memory Search Functionality.
* Improved responses using previously stored information.

Part C – RAG-Powered AI Agent

Description

This section extends the AI Agent by integrating Retrieval-Augmented Generation (RAG) with its existing tools.

The agent can access a university knowledge base and retrieve relevant information from stored documents. It combines document retrieval with mathematical calculations and memory search to provide more useful responses.

Available Tools

* Calculator Tool: Performs mathematical calculations.
* Memory Search Tool: Retrieves previously stored user information.
* RAG Search Tool: Retrieves relevant information from a university knowledge base.

Tasks Implemented

* Integrated the existing university RAG system.
* Connected the RAG Search Tool to the AI Agent.
* Registered multiple tools with the agent.
* Implemented tool selection based on user requests.
* Retrieved information from university documents.
* Generated answers using retrieved document context.

Output

The AI Agent can answer university-related questions by retrieving information from the knowledge base. The demonstrated output includes retrieved information and source document details such as the document name and page number.

Part D – Integrating Google Calendar

Description

This section introduces Google Calendar integration to extend the AI Agent’s capabilities beyond local tools.

The agent connects to the Google Calendar API using OAuth authentication and supports retrieving existing calendar events and creating new events through natural-language instructions.

Tasks Implemented

* Created a Google Cloud project.
* Enabled the Google Calendar API.
* Configured OAuth authentication.
* Created OAuth credentials.
* Connected Google Calendar to the AI Agent.
* Configured calendar event retrieval.
* Configured calendar event creation.
* Tested calendar operations through the agent.

Main Functionalities

* Get Calendar Events: Retrieves existing calendar events and checks the user’s schedule.
* Create Calendar Event: Creates new events in the user’s Google Calendar.

Output

The AI Agent can retrieve calendar events and create new calendar entries using natural-language requests. The lab demonstrates the configuration and execution of both calendar operations.

Part E – Workflow Automation Using n8n

Description

This section explores visual workflow automation using n8n and Docker. The objective is to connect a locally hosted LLM with an AI Agent, memory, and external services through a visual workflow.

Ollama is used to provide the local language model, while n8n manages the workflow execution and integration of different components.

Tasks Implemented

* Installed Docker Desktop.
* Created an n8n Docker volume.
* Started the n8n container.
* Accessed the local n8n interface.
* Created a new workflow.
* Configured an AI Agent node.
* Integrated the Ollama Chat Model.
* Configured the local Ollama connection.
* Added Simple Memory.
* Integrated Google Calendar tools.
* Configured AI Agent system instructions.
* Connected the workflow components.
* Tested the completed workflow.

Main Workflow Components

* Chat Message Trigger.
* AI Agent.
* Ollama Chat Model.
* Simple Memory.
* Get Many Events in Google Calendar.
* Create Event in Google Calendar.

Output

A visual AI Agent workflow that allows users to communicate with a locally hosted LLM through a chat interface. The agent can maintain conversation context, retrieve Google Calendar events, and create new calendar events through connected workflow tools.

Learning Outcomes

* Understanding AI Agent architecture.
* Implementing tool calling and tool execution.
* Integrating multiple external tools.
* Developing persistent memory using SQLite.
* Combining RAG with AI Agents.
* Integrating Google Calendar using OAuth.
* Understanding workflow automation with n8n.
* Connecting locally hosted LLMs with external services.
* Developing practical AI automation applications.

⸻

Additional Exercise – Intelligent University Assistant

Description

This additional exercise focuses on designing an intelligent university assistant capable of supporting students and university staff by automating repetitive administrative tasks.

The proposed system uses a conversational interface through which users can submit requests using natural language. An AI Agent processes these requests and selects appropriate tools to retrieve information or perform specific operations.

Retrieval-Augmented Generation (RAG) is used to access university knowledge and provide document-based answers, while Google Calendar integration supports schedule checking and event creation after user approval.

The system is also designed to interact with Google Sheets for reading and updating student records, Google Docs for document generation, and Gmail for sending notifications.

This exercise combines different AI technologies and external services into a unified intelligent assistant for university-related activities.

Objective

To design an integrated AI-powered university assistant that combines LLMs, RAG, AI Agents, external APIs, and workflow automation to simplify university-related administrative tasks.

Technologies and Concepts

* Python
* Large Language Models
* Retrieval-Augmented Generation
* AI Agents
* n8n
* Google Calendar
* Google Sheets
* Google Docs
* Gmail
* APIs
* OAuth Authentication
* Workflow Automation
* Agent Memory

Proposed System Functionalities

1. Conversational Interface: Receives requests through a chat interface.
2. AI Agent: Understands user requests and selects appropriate tools.
3. University Knowledge Retrieval: Uses RAG to retrieve relevant information from university documents.
4. Calendar Management: Checks Google Calendar for available times and existing events.
5. Event Creation: Creates calendar events after obtaining user approval.
6. Student Record Management: Reads and updates student records using Google Sheets.
7. Document Generation: Generates documents using Google Docs.
8. Email Notifications: Sends notifications and messages through Gmail.

Expected Output

An intelligent university assistant capable of understanding natural-language requests, retrieving university information, managing calendar activities, interacting with student records, generating documents, and sending notifications through integrated services.

Learning Outcomes

* Understanding integrated AI assistant architectures.
* Combining LLMs and RAG.
* Applying AI Agent tool selection.
* Integrating external APIs.
* Automating administrative workflows.
* Understanding OAuth authentication.
* Exploring practical applications of AI in university environments.

⸻

Overall Learning Outcomes

Through these practical laboratory exercises, the following technical skills and concepts are explored:

1. Natural Language Processing

* Text Preprocessing.
* Tokenization.
* Bag of Words.
* TF-IDF.
* Sentiment Analysis.
* Text Feature Extraction.

2. Machine Learning and Deep Learning

* Classification Algorithms.
* Model Training.
* Training and Validation.
* Loss Functions.
* Backpropagation.
* Model Evaluation.

3. Transformer and LLM Development

* Transformer Architecture.
* Token and Positional Embeddings.
* Multi-Head Self-Attention.
* Next-Token Prediction.
* Language Model Training.
* Text Generation.
* Perplexity.

4. LLM Fine-Tuning

* Parameter-Efficient Fine-Tuning.
* LoRA.
* QLoRA.
* Quantization.
* Supervised Fine-Tuning.
* Model Comparison.

5. Retrieval-Augmented Generation

* Document Processing.
* Text Chunking.
* Embedding Generation.
* Vector Databases.
* Semantic Search.
* Context-Based Answer Generation.
* Advanced Retrieval Strategies.

6. AI Agent Development

* Tool Calling.
* Agent Execution Loops.
* Multiple Tool Integration.
* Short-Term Memory.
* Long-Term Memory.
* SQLite Integration.
* RAG-Powered Agents.

7. Workflow Automation and API Integration

* n8n.
* Docker.
* Google Calendar API.
* OAuth Authentication.
* External API Integration.
* Automated Workflows.

⸻

Technologies and Tools

The following technologies and frameworks are explored throughout the practical sessions.

Category	Technologies
Programming Language	Python
Data Processing	Pandas, NumPy
Natural Language Processing	NLTK, Scikit-learn
Data Visualization	Matplotlib, Seaborn
Deep Learning	PyTorch
LLM Frameworks	Hugging Face Transformers, LangChain
Fine-Tuning	PEFT, TRL, BitsAndBytes
Local LLM Runtime	Ollama
Language Models	Llama 3.2 3B, Qwen2.5, SmolLM2
Embedding Models	Qwen3 Embedding 0.6B
Vector Database	ChromaDB
Web Applications	Streamlit, Gradio
Database	SQLite
Workflow Automation	n8n
Containerization	Docker
API Integration	Google Calendar API, OAuth

⸻

Conclusion

These practical laboratory exercises provide hands-on experience in developing AI-powered applications, starting from traditional NLP and Machine Learning techniques and progressing towards advanced Generative AI systems.

The exercises demonstrate how language models can be trained, fine-tuned, connected to external knowledge sources, and integrated with tools to perform real-world tasks.

By exploring Transformer models, LLM fine-tuning, Retrieval-Augmented Generation, AI Agent development, persistent memory, API integration, and workflow automation, these practical sessions provide a strong foundation for understanding and developing modern LLM-based applications.

Module: PUSL 3205 – Large Language Models and Generative AI

Repository: Practical Laboratory Exercises

Programming Language: Python

Main Focus Areas: NLP, Machine Learning, Deep Learning, LLMs, RAG, AI Agents, and Workflow Automation.
