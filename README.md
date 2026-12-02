<h1 align="center">PUSL3205 — Large Language Models &amp; Generative AI</h1>
<h3 align="center">Practical Learning Portfolio | Academic Year 2026/27</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Module-PUSL3205-183B66?style=for-the-badge" alt="Module PUSL3205">
  <img src="https://img.shields.io/badge/Portfolio-6_Labs-2563EB?style=for-the-badge" alt="Six laboratory activities">
  <img src="https://img.shields.io/badge/Focus-NLP_%7C_Transformers_%7C_RAG_%7C_Agents-0F766E?style=for-the-badge" alt="Portfolio topics">
</p>

<p align="center">
  <strong>Student:</strong> Ravindu Rajapaksha &nbsp; | &nbsp;
  <strong>Student ID:</strong> 10965292
</p>

---

## Welcome to the portfolio

This repository brings together the practical activities, implementation files, Jupyter notebooks, experiments, results, screenshots, and reflections prepared for **PUSL3205 — Large Language Models and Generative AI**.

The portfolio follows a learning journey from traditional Natural Language Processing (NLP) and machine-learning classification to Transformer language modelling, parameter-efficient fine-tuning, Retrieval-Augmented Generation (RAG), and tool-using AI agents. It records both the work carried out and the important limitations observed during experimentation.

The sections below provide a detailed overview of the laboratory sheets and explain how the supplied work relates to each activity. Use the individual laboratory READMEs for the complete setup instructions, file-level explanations, and evidence.

## Quick navigation

| Section | What you will find |
|---|---|
| [Lab 01 — Sentiment Analysis](#lab-01--sentiment-analysis-using-traditional-machine-learning) | Text cleaning, BOW, TF-IDF, classifiers and evaluation |
| [Lab 02 — FocusMate](#lab-02--llms-in-everyday-life-focusmate) | Group product-design task and AI system concept |
| [Lab 03 — Tiny Transformer](#lab-03--developing-a-tiny-transformer-language-model) | Character-level next-token prediction and generation |
| [Lab 04 — LoRA / QLoRA](#lab-04--fine-tuning-an-llm-using-lora--qlora) | Domain adaptation and base-versus-fine-tuned evaluation |
| [Lab 05 — University RAG](#lab-05--retrieval-augmented-generation-university-knowledge-assistant) | Multiple-PDF RAG system and advanced RAG design task |
| [Lab 06 — AI Agents](#lab-06--tool-using-ai-agents-and-workflow-automation) | Tools, memory, RAG, Calendar and university assistant |
| [Technical skills](#technical-skills-developed) | Tools and concepts practised |
| [Evidence and reproducibility](#evidence-reproducibility-and-limitations) | Screenshots, saved results and environment notes |

---

## Portfolio at a glance

The six activities cover different stages in the development of language-based AI systems.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%201/README.md">
      <h3>01 · Traditional NLP</h3>
      <p>Prepare labelled review text, explore sentiment patterns, represent text with BOW and TF-IDF, train classifiers, and evaluate predictions.</p>
      <p><a href="Lab%20Sheet%201/README.md">Open Lab 01 documentation →</a> · <a href="Lab%20Sheet%201/Lab%20sheet%201.pdf">Original lab sheet (PDF)</a></p>
    </td>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%202/README.md">
      <h3>02 · AI Product Design</h3>
      <p>Use an LLM as a product-development partner to turn an everyday student challenge into a proposed AI product concept.</p>
      <p><a href="Lab%20Sheet%202/README.md">Open Lab 02 documentation →</a> · <a href="Lab%20Sheet%202/Lab%20sheet%202.pdf">Original lab sheet (PDF)</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%203/README.md">
      <h3>03 · Tiny Transformer</h3>
      <p>Build a small autoregressive Transformer, train it to predict the next character, monitor loss, and generate story continuations.</p>
      <p><a href="Lab%20Sheet%203/README.md">Open Lab 03 documentation →</a> · <a href="Lab%20Sheet%203/Lab%20sheet%203.pdf">Original lab sheet (PDF)</a></p>
    </td>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%204/README.md">
      <h3>04 · LoRA / QLoRA Fine-Tuning</h3>
      <p>Adapt a compact instruction model to a specific customer-support domain and compare it with the original base model.</p>
      <p><a href="Lab%20Sheet%204/README.md">Open Lab 04 documentation →</a> · <a href="Lab%20Sheet%204/Lab%20sheet%204.pdf">Original lab sheet (PDF)</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%205/README.md">
      <h3>05 · Retrieval-Augmented Generation</h3>
      <p>Build a document-grounded university assistant that indexes multiple PDFs, retrieves relevant passages, and answers with source information.</p>
      <p><a href="Lab%20Sheet%205/README.md">Open Lab 05 documentation →</a> · <a href="Lab%20Sheet%205/Lab%20sheet%205.pdf">Original lab sheet (PDF)</a></p>
    </td>
    <td width="50%" valign="top">
      <a href="Lab%20Sheet%206/README.md">
      <h3>06 · Tool-Using AI Agents</h3>
      <p>Connect a local LLM to tools, persistent memory, document retrieval, desktop functions, and selected Google services.</p>
      <p><a href="Lab%20Sheet%206/README.md">Open Lab 06 documentation →</a> · </p>
    </td>
  </tr>
</table>

## Learning progression

The activities can be understood as a sequence of increasingly capable language-based systems:

```mermaid
flowchart TD
    A[01 · NLP foundations<br/>Text features and classification]
    B[02 · AI product thinking<br/>User problem and system design]
    C[03 · Transformer modelling<br/>Attention and next-token prediction]
    D[04 · Model adaptation<br/>LoRA and QLoRA]
    E[05 · Grounded generation<br/>Retrieval-Augmented Generation]
    F[06 · Agentic systems<br/>Tools, memory and integrations]
    A --> B --> C --> D --> E --> F
```

The first activity provides a foundation in text processing and evaluation. The later activities introduce neural language modelling, fine-tuning, retrieval of external knowledge, and controlled actions through tools.

---

# Laboratory summaries

## Lab 01 — Sentiment Analysis Using Traditional Machine Learning

<p align="center">
  <img src="Lab%20Sheet%201/Screenshots/04-sentiment-distribution-chart.png" alt="Positive and negative sentiment distribution" width="78%">
</p>

**Original sheet:** [Lab sheet 1 (PDF)](Lab%20Sheet%201/Lab%20sheet%201.pdf) · **Implementation:** [Lab 01 README](Lab%20Sheet%201/README.md) · **Notebook:** [sentiment_analysis.ipynb](Lab%20Sheet%201/Notebook/sentiment_analysis.ipynb)

### Purpose of the activity

The first laboratory introduces basic NLP through binary sentiment classification. The practical uses the **UCI Sentiment Labelled Sentences Dataset**, which contains review sentences from Amazon, IMDb, and Yelp. Each sentence is assigned one of two labels: `0` for negative sentiment and `1` for positive sentiment.

The sheet specifies a one-hour Python practical using Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, and Seaborn.

### What the original lab sheet asks you to do

1. Download and load the labelled sentiment dataset.
2. Clean the text by converting it to lowercase, removing unnecessary characters and punctuation, removing extra whitespace, and creating a clean-text field.
3. Compare original sentences with their preprocessed versions.
4. Explore positive and negative examples, frequent words, and differences in vocabulary between the two classes.
5. Split the dataset into training and testing subsets.
6. Create a Bag of Words (BOW) representation.
7. Train a machine-learning classifier, such as SVM or Logistic Regression.
8. Evaluate it using Accuracy, Precision, Recall, and F1-score, and test it with a new sentence.

### Work recorded in this portfolio

The notebook loads the data into a Pandas DataFrame, keeps the original text, prepares a cleaned-text column, explores class balance and frequent vocabulary, and visualises positive-versus-negative word patterns. It then compares two feature/model combinations:

| Pipeline | Text representation | Classifier |
|---|---|---|
| Model A | Bag of Words (unigrams and bigrams) | Logistic Regression |
| Model B | TF-IDF (unigrams and bigrams) | Linear Support Vector Machine |

The split recorded in the notebook is stratified, with 80% used for training and 20% for testing. The saved performance comparison reports the following results:

| Metric | BOW + Logistic Regression | TF-IDF + Linear SVM |
|---|---:|---:|
| Accuracy | 83.45% | 83.45% |
| Precision | 85.50% | 85.50% |
| Recall | 80.87% | 80.87% |
| F1-score | 83.12% | 83.12% |

These are the values in the saved `model_performance_comparison.csv`; they do not show one model outperforming the other. The notebook's automatic selection retained BOW + Logistic Regression because it appeared first when the maximum F1-score was selected.

> **Dataset validation point:** The submitted notebook records **2,748 loaded rows** (2,198 training and 550 testing), while the UCI dataset description specifies 3,000 sentences. The reason for the difference is not established in the supplied files. It should be checked before describing this run as using the complete 3,000-row dataset.

### What this lab demonstrates

This practical shows how unstructured language is converted into numerical features before classification. It also demonstrates why an evaluation should use more than accuracy: precision, recall, F1-score, class reports, and confusion matrices reveal different aspects of classification behaviour. Testing new sentences demonstrates the complete prediction pipeline, while the dataset-count discrepancy is an important reproducibility limitation.

**Evidence and files:** [Sentiment analysis notebook](Lab%20Sheet%201/Notebook/sentiment_analysis.ipynb) · [Model comparison CSV](Lab%20Sheet%201/results/model_performance_comparison.csv) · [Classification reports](Lab%20Sheet%201/results/) · [Screenshot gallery](Lab%20Sheet%201/Screenshots/)

---

## Lab 02 — LLMs in Everyday Life: FocusMate

<p align="center">
  <img src="Lab%20Sheet%202/ScreenShots/FocusMate%20System%20Architecture%20Infographic.png" alt="FocusMate proposed system architecture" width="92%">
</p>

**Original sheet:** [Lab sheet 2 (PDF)](Lab%20Sheet%202/Lab%20sheet%202.pdf) · **Implementation record:** [Lab 02 README](Lab%20Sheet%202/README.md) · **Group documents:** [Group activity folder](Lab%20Sheet%202/group-activity/)

### Purpose of the activity

This is a group-based product-design exercise. The lab asks students to use an LLM as a product-development partner to explore an everyday student challenge, create an innovative product concept, identify its target users and key features, and prepare a visual prototype or mock-up. The final presentation is specified as **2–3 minutes per group** and should briefly explain the problem, proposed product, development process, and how the group used an LLM.

### The eight challenge options in the sheet

| Group | Student challenge | Product-design goal |
|---|---|---|
| 1 | The Forgetful Student | Help students remember and manage items needed throughout the day. |
| 2 | The Distracted Student | Help students reduce distractions and maintain study focus. |
| 3 | The Food Waster | Reduce unnecessary food waste and help students use or share surplus food. |
| 4 | The Dehydrated Student | Encourage better water-drinking habits during the day. |
| 5 | The Busy Student | Help students organise study, activities, personal time, and deadlines. |
| 6 | The Plastic Problem | Make reducing single-use plastic easier and more attractive. |
| 7 | The Overloaded Student | Help students organise, carry, or reduce the items they take to university. |
| 8 | The Budget-Challenged Student | Help students understand and manage everyday spending. |

### Selected group activity — Group 02: The Distracted Student

The submitted group work addresses difficulty maintaining concentration because of social-media notifications, mobile applications, environmental noise, interruptions, and reduced attention during long study sessions. The team proposed **FocusMate — an AI-Powered Student Focus Management System**.

The concept combines three components:

| Component | Proposed role |
|---|---|
| Smart headset | Active Noise Cancellation, adaptive transparency, configurable audio, and priority audio notifications. |
| AI-powered mobile application | Study-session management, context-aware application blocking, notification prioritisation, analytics, recommendations, and an optional study assistant. |
| AI eye-tracking camera | Estimates gaze direction, eye closure, and possible drowsiness, then passes confidence-aware signals to the application. |

### Main proposed features

- **Intelligent noise management:** reduce distracting background noise while allowing safety sounds to pass through where supported.
- **Context-aware application blocking:** let students restrict selected apps while allowing educational use cases where operating-system permissions make that possible.
- **Notification prioritisation:** use NLP to classify messages into critical, important, normal, and distracting categories, with user-configurable overrides.
- **Attention and drowsiness estimates:** consider eye-closure indicators such as Eye Aspect Ratio (EAR) and PERCLOS, calibration, individual baselines, and other signals before making a suggestion.
- **Adaptive focus and recovery:** personalise session lengths and breaks, and suggest a short break or other recovery action when appropriate.
- **Optional LLM study assistant:** summarise learning notes, explain difficult concepts, and generate revision questions or quizzes.
- **Study planning and analytics:** connect study sessions with calendars and provide trends for study time, session completion, and interruptions.

### How AI is proposed to be used

| AI area | Proposed responsibility |
|---|---|
| Computer Vision | Estimate gaze, eye closure, and visual-attention patterns. |
| Natural Language Processing | Classify and prioritise notification text. |
| Machine Learning | Learn individual study and application-use patterns. |
| Recommendation logic | Combine available signals and user preferences to suggest study actions. |
| Large Language Model | Support the optional study assistant with summaries, explanations, and quizzes. |

### Responsible-design considerations

The group README explicitly treats camera results as estimates, not definitive proof of concentration or understanding. It also identifies privacy, consent, camera permission, accessibility, user control, cost, and technical limitations. Students should be able to disable camera monitoring and configure what is blocked or prioritised. Headset noise isolation should not prevent important safety sounds from being heard.

**What was delivered:** two visual infographics, a product concept, feature design, proposed AI architecture, group discussion/outcome records, and an evaluation plan. The README correctly states that FocusMate is a **proposed design**, not a fully built or experimentally validated system.

**Evidence and files:** [FocusMate concept infographic](Lab%20Sheet%202/ScreenShots/FocusMate_%20AI%20Student%20Focus%20System.png) · [System architecture infographic](Lab%20Sheet%202/ScreenShots/FocusMate%20System%20Architecture%20Infographic.png) · [Discussion summary](Lab%20Sheet%202/group-activity/discussion-summary.md) · [Activity outcomes](Lab%20Sheet%202/group-activity/activity-outcomes.md)

---

## Lab 03 — Developing a Tiny Transformer Language Model

<p align="center">
  <img src="Lab%20Sheet%203/Lab_3%20TinyTransformer/Results/training_loss.png" alt="Tiny Transformer training and validation loss" width="86%">
</p>

**Original sheet:** [Lab sheet 3 (PDF)](Lab%20Sheet%203/Lab%20sheet%203.pdf) · **Implementation record:** [Lab 03 README](Lab%20Sheet%203/README.md) · **Project folder:** [Lab_3 TinyTransformer](Lab%20Sheet%203/Lab_3%20TinyTransformer/)

### Purpose of the activity

This practical moves from using existing machine-learning classifiers to building a small language model. The sheet asks students to load the **`roneneldan/TinyStories`** dataset from Hugging Face, prepare text for next-token prediction, implement a Transformer, train it, evaluate it, and generate stories from a starting prompt.

### What the original lab sheet asks you to do

1. Load and explore TinyStories, including example stories and their text lengths.
2. Select a small subset and preprocess it using character-level tokenisation or another tokenizer.
3. Build input and target sequences so the model learns to predict the next token.
4. Implement token embeddings, positional embeddings, masked multi-head self-attention, feed-forward layers, residual connections, and layer normalisation.
5. Initialise model parameters, choose a loss function, and configure an optimiser.
6. Train using cross-entropy loss, backpropagation, and parameter updates.
7. Record and plot training and validation loss over epochs.
8. Evaluate using validation loss and perplexity.
9. Generate story continuations from prompts such as “Once upon a time”.
10. Change model settings such as layer count, attention heads, or epochs and compare their effects.
11. Save the trained model and configuration. A Gradio chat window is listed as optional.

### What is implemented in this portfolio

The supplied project contains a Python implementation divided into modules for data loading, model definition, training, generation, configuration, and experiments. It also contains saved model checkpoints, vocabulary/configuration files, experiment summaries, sample/generated stories, a training-history record, a loss graph, and a test file. The optional chat interface is represented by `chat_app.py` and the screenshots in the project folder.

The saved baseline run summary records:

| Item | Recorded value |
|---|---:|
| Dataset | `roneneldan/TinyStories` |
| Training stories | 1,500 |
| Validation stories | 200 |
| Tokenisation | Character-level with PAD, UNK, BOS, EOS tokens |
| Vocabulary size | 81 |
| Transformer layers | 3 |
| Attention heads | 4 |
| Context / block size | 128 |
| Completed epochs | 5 |
| Trainable parameters | 621,824 |
| Validation loss | 1.611362 |
| Validation perplexity | 5.009629 |
| Recorded device | CPU |

Additional experiment records compare fewer Transformer layers, fewer attention heads, and a different number of training epochs. The corresponding configuration and validation-loss information is stored under `Results/experiments/` and in the experiment comparison files.

### What this lab demonstrates

A causal (autoregressive) Transformer uses masked self-attention so that a token prediction can depend on earlier positions without seeing future target tokens. The practical connects that architecture to a complete training loop: prepare shifted sequences, compute next-token loss, update parameters, monitor validation behaviour, and sample output from a prompt.

The saved generated text is experimental. A small model trained on a limited subset may produce misspellings, incoherent phrases, or weak story structure; lower loss is useful evidence about prediction on the validation subset, but it does not by itself establish high-quality story generation.

**Evidence and files:** [Main entry point](Lab%20Sheet%203/Lab_3%20TinyTransformer/main.py) · [Transformer modules](Lab%20Sheet%203/Lab_3%20TinyTransformer/tiny_transformer_lab/) · [Training summary](Lab%20Sheet%203/Lab_3%20TinyTransformer/Results/run_summary.json) · [Evaluation metrics](Lab%20Sheet%203/Lab_3%20TinyTransformer/Results/evaluation_metrics.json) · [Experiment comparison](Lab%20Sheet%203/Lab_3%20TinyTransformer/Results/experiment_comparison.json) · [StoryForge screenshots](Lab%20Sheet%203/Lab_3%20TinyTransformer/screenshots/)

---

## Lab 04 — Fine-Tuning an LLM Using LoRA / QLoRA

<p align="center">
  <img src="Lab%20Sheet%204/Results/figures/training_validation_loss.png" alt="ByteNova training and validation loss" width="86%">
</p>

**Original sheet:** [Lab sheet 4 (PDF)](Lab%20Sheet%204/Lab%20sheet%204.pdf) · **Implementation record:** [Lab 04 README](Lab%20Sheet%204/README.md) · **Notebook:** [PUSL3205_Lab04_LoRA_QLoRA.ipynb](Lab%20Sheet%204/NoteBook/PUSL3205_Lab04_LoRA_QLoRA.ipynb)

### Purpose of the activity

This lab investigates how an existing instruction-tuned language model can be adapted to a focused domain without updating all of its parameters. The sheet introduces **LoRA (Low-Rank Adaptation)** and **QLoRA (Quantised LoRA)** as parameter-efficient fine-tuning approaches.

### What the original lab sheet asks you to do

1. Install the relevant libraries: Transformers, Datasets, PEFT, TRL, Accelerate, and BitsAndBytes.
2. Check whether a GPU is available and record its type and memory; explain why a GPU is useful for fine-tuning.
3. Select a small instruction-tuned causal language model compatible with the available hardware. The sheet gives Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct as examples.
4. Prepare a domain-specific dataset containing at least 30 question-and-answer pairs.
5. Configure LoRA through PEFT. Where supported and useful for limited GPU memory, use QLoRA with 4-bit quantisation.
6. Apply supervised fine-tuning with a supported workflow such as TRL's `SFTTrainer`.
7. Compare the original and fine-tuned models on the same questions, including questions not present in the training data.

### What is implemented in this portfolio

The notebook implements a computer-shop customer-support example for **TechZone**. The supplied `Dataset.csv` contains 40 question-answer records, exceeding the sheet's minimum of 30. The notebook:

- checks the runtime, GPU availability, GPU memory, and BitsAndBytes availability;
- selects QLoRA on a compatible CUDA/BitsAndBytes environment and falls back to ordinary LoRA when that configuration is not available;
- loads `Qwen/Qwen2.5-0.5B-Instruct` and formats the domain examples using the model's chat template;
- creates an 80/20 training-validation split and keeps a separate set of unseen test questions;
- configures LoRA adapter layers and uses TRL's `SFTTrainer` for supervised fine-tuning;
- records training/evaluation loss, model responses, comparisons, and evaluation files.

The LoRA configuration in the notebook uses rank 8, alpha 16, and dropout 0.05. When QLoRA is selected, the notebook configures 4-bit NF4 quantisation. The notebook also records why precision settings and GPU compatibility matter to the training process.

### Interpreting the evaluation

The saved result folders compare original and fine-tuned responses, include seen/unseen question records, and contain reviewed evaluation CSV files. The reviewed 28-response comparison records strict factual accuracy of 7.14% for the original model, 10.71% for Experiment 01, and 14.29% for Experiment 02. A separate fresh 12-question evaluation records 16.67% for the original model and 41.67% for each fine-tuned experiment.

These small evaluations show improvements on selected examples, but they also show that fine-tuning does not automatically make a model factually reliable. The assessment files distinguish proposed/AI-assisted assessments from reviewed results; these figures should not be presented as a large, independent human evaluation. The project README therefore recommends reviewing answers manually and reporting the evaluation method transparently.

**Evidence and files:** [Dataset CSV](Lab%20Sheet%204/NoteBook/Dataset.csv) · [Notebook](Lab%20Sheet%204/NoteBook/PUSL3205_Lab04_LoRA_QLoRA.ipynb) · [Baseline responses](Lab%20Sheet%204/Results/baseline/baseline_responses.csv) · [Fine-tuned responses](Lab%20Sheet%204/Results/fine_tuned/fine_tuned_responses.csv) · [Reviewed metrics](Lab%20Sheet%204/Results/evaluation/reviewed/final_model_metrics.csv) · [Fresh evaluation](Lab%20Sheet%204/Results/fresh_evaluation/fresh_model_metrics.csv)

---

## Lab 05 — Retrieval-Augmented Generation: University Knowledge Assistant

<p align="center">
  <img src="Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/ScreenShot/01_application_interface.png" alt="University RAG assistant application interface" width="92%">
</p>

**Original sheet:** [Lab sheet 5 (PDF)](Lab%20Sheet%205/Lab%20sheet%205.pdf) · **Implementation record:** [Lab 05 README](Lab%20Sheet%205/README.md) · **Application:** [Lab-05 University_RAG_Assistant](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/)

### Purpose of the activity

The fifth laboratory introduces **Retrieval-Augmented Generation (RAG)**. Instead of expecting a language model to answer every university question from its learned parameters, a RAG system first retrieves relevant content from user-provided documents and then supplies that content to the language model as evidence for the answer.

### What the original lab sheet asks you to do

The sheet first guides students through a local Python RAG environment. It specifies Python virtual-environment setup, installation of LangChain and related packages, ChromaDB, Streamlit, PDF/document tooling, and Ollama. The example local models are **Llama 3.2 3B** for answer generation and **Qwen3 Embedding 0.6B** for producing document/query embeddings.

The basic workflow is to create an ingestion script, create a RAG pipeline, build a small chat interface, and test it. The main extension task asks students to modify the application so it can read multiple PDFs and allow users to upload their own PDFs and ask questions about them.

### Implemented RAG workflow

The submitted University AI Assistant follows this pipeline:

```mermaid
flowchart TD
    A[Upload or place PDF documents] --> B[Extract text and page metadata]
    B --> C[Split text into overlapping chunks]
    C --> D[Qwen3 Embedding model]
    D --> E[(ChromaDB vector store)]
    Q[User question] --> QE[Question embedding]
    QE --> R[Similarity retrieval]
    E --> R
    R --> CXT[Retrieved document context]
    CXT --> L[Llama 3.2 3B via Ollama]
    L --> ANS[Answer with source document/page]
    ANS --> UI[Streamlit interface]
    ANS --> LOG[Results.txt log]
```

The project supports multiple PDFs, extracts text page by page, chunks the content with overlap, creates embeddings, stores vectors in ChromaDB, retrieves relevant chunks for a question, and sends the evidence to Llama 3.2 3B. The interface displays the answer and source information. The application is instructed to indicate when the available document evidence does not contain an answer. Successful question/answer activity is recorded in `Results.txt` with timestamps and source-page information.

The project settings record a target chunk size of 800 characters, chunk overlap of 120, and top-k retrieval of 4. These are configurable starting values for the practical, not universal best settings.

### Advanced RAG group activity in the sheet

The final part of Lab Sheet 5 asks groups to investigate limitations of a basic RAG system that uses fixed-size chunking, dense-vector retrieval, and top-k similarity search. Each group is asked to improve at least one limitation, implement and evaluate the enhanced design, and compare it with the basic system.

| Group | Advanced RAG direction | Main investigation |
|---|---|---|
| 1 | Hybrid Retrieval and Reranking | Combine BM25 and vector retrieval, rank fusion, and reranking; compare Recall@5, MRR, answer correctness, and latency. |
| 2 | Context-Aware / Hierarchical RAG | Compare fixed-size, section-based, and parent-child chunking for long academic handbooks. |
| 3 | Corrective and Evidence-Verified RAG | Add retrieval-quality checks and retries; assess unsupported answers and abstention accuracy. |
| 4 | Knowledge Graph RAG | Extract entities such as programmes, modules, prerequisites, and departments; evaluate multi-hop academic questions. |
| 5 | Multilingual University RAG | Test English, Sinhala, and Tamil questions using multilingual embeddings, query translation, and cross-lingual retrieval. |

The expected group deliverables are a working enhanced application, an architecture diagram, source code and setup instructions, an evaluation dataset with questions/reference answers/supporting documents, baseline-versus-proposed experimental results, a technical report, and a live demonstration. The sheet emphasises trade-offs between retrieval quality, answer reliability, computational cost, and system complexity.

### Evaluation and limitations

The submitted repository includes development and held-out evaluation records, prompt trials, manual-review templates, and comparison figures. These files allow retrieval, citation, answer, abstention, and response-time behaviour to be inspected separately. That separation matters: retrieving the correct page does not guarantee that the generated answer is complete or that every citation is correct. Results should be interpreted in light of the small evaluation sets and the specific university documents used.

**Evidence and files:** [Application code](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/app.py) · [Ingestion pipeline](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/ingest.py) · [RAG pipeline](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/rag_pipeline.py) · [Configuration](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/config.py) · [Screenshots](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/ScreenShot/) · [Evaluation records](Lab%20Sheet%205/Lab-05%20University_RAG_Assistant/results/evaluation/)

---

## Lab 06 — Tool-Using AI Agents and Workflow Automation

<p align="center">
  <img src="Lab%20Sheet%206/screenshots/Part-C/03_RAG_Search_Tool_Retrieval_Results.png.png" alt="Lab 06 agent invoking a university RAG search tool" width="92%">
</p>

**Documentation supplied:** [Lab 06 README](Lab%20Sheet%206/README.md) · **Source code:** [src folder](Lab%20Sheet%206/src/) · **Google setup:** [Google API setup guide](Lab%20Sheet%206/google/GOOGLE_SETUP.md)


### Purpose and environment

The supplied Lab 06 project demonstrates how a locally run language model can select and call tools instead of only generating free-form text. The README recommends Windows 10/11 for desktop automation, Python 3.11 or newer, Ollama, the `llama3.2:3b` chat model, and `nomic-embed-text` for local RAG embeddings. Docker is listed as necessary only for the n8n component, and a Google account/API configuration is required for the Calendar and Workspace-related exercises.

### Practical components represented in the supplied project

| Part | Component | What it demonstrates |
|---|---|---|
| A | Calculator agent | Safely evaluates arithmetic requests through a calculator tool. |
| A extension | Multiple-tools agent | Chooses between tools for calculations, date/time, file search, file creation, system information, and supported Windows desktop actions. |
| B | Persistent memory | Stores explicitly supplied facts in SQLite and retrieves them again, including after restarting the program. |
| C | RAG-powered agent | Calls a document-search tool backed by a local Chroma index to retrieve university information from PDF, TXT, or Markdown sources. |
| D | Google Calendar | Lists calendar events and supports event creation after explicit confirmation. |
| Final exercise | Intelligent University Assistant | Combines university RAG, memory search, calculator, Calendar operations, and Google Sheets/Docs/Gmail functions. |

The code is organised into shared agent/tool-loop logic, configuration, desktop tools, memory storage, RAG storage, Google-service helpers, and separate modules for each practical part. PowerShell launchers are provided to start the activities in order.

### Tool use, permissions, and human oversight

An agent can affect external systems, so the README includes safeguards. File operations are restricted to a configured workspace. The sample memory stores a limited set of explicitly stated facts rather than silently claiming to understand every conversation. Google write actions such as creating calendar events, updating Sheets, creating Docs, or sending Gmail messages require the user to type `YES` in the terminal. The README also recommends using dummy student data unless access to real personal data has been explicitly authorised.

The screenshots show evidence for file search and creation, memory storage/retrieval and persistence, RAG search, and Calendar listing/event creation. Tests are provided for the safe calculator and memory store.

**Evidence and files:** [Calculator agent](Lab%20Sheet%206/src/part_a_calculator_agent.py) · [Multiple-tools agent](Lab%20Sheet%206/src/part_a_multiple_tools_agent.py) · [Memory agent](Lab%20Sheet%206/src/part_b_memory_agent.py) · [RAG agent](Lab%20Sheet%206/src/part_c_rag_agent.py) · [Calendar agent](Lab%20Sheet%206/src/part_d_google_calendar.py) · [Final assistant](Lab%20Sheet%206/src/part_f_university_assistant.py) · [Tests](Lab%20Sheet%206/tests/)

---

## Technical skills developed

| Area | Concepts and tools | Laboratory |
|---|---|---|
| NLP data preparation | Text cleaning, class labels, frequency analysis, train/test splitting | 01 |
| Traditional machine learning | BOW, TF-IDF, Logistic Regression, Linear SVM | 01 |
| AI product thinking | User problem analysis, proposed AI architecture, feature design, responsible design | 02 |
| Transformer fundamentals | Character-level tokenisation, embeddings, masked self-attention, residual paths, LayerNorm | 03 |
| Language-model training | Next-token prediction, cross-entropy loss, optimisation, perplexity, text generation | 03 |
| Parameter-efficient adaptation | PEFT, LoRA, 4-bit QLoRA, SFTTrainer, adapter-based training | 04 |
| Retrieval systems | PDF text extraction, chunking, embeddings, vector databases, semantic retrieval | 05, 06 |
| LLM applications | Local Ollama models, Streamlit, Gradio, grounded answer generation | 03, 05 |
| Agent development | Tool calling, safe calculator, state, persistent memory, desktop and API tools | 06 |
| Evaluation | Classification metrics, validation loss, perplexity, seen/unseen questions, retrieval/citation checks | 01, 03, 04, 05 |
| Reproducible development | Python environments, dependency files, notebooks, tests, saved results, Git/GitHub | 01–06 |

## Evidence, reproducibility, and limitations

This repository retains the notebooks, source files, result tables, model/configuration artefacts, screenshots, and lab-specific documentation that were included in the supplied archive. The individual lab READMEs explain the required environment and run commands in more detail.

A few points should be kept in mind when interpreting the evidence:

- Screenshots and saved result files document the supplied work; they are not proof that every experiment has just been re-run on a different computer.
- Training or generation can change with the model revision, seed, hardware, package versions, sampling settings, dataset and runtime configuration.
- Lab 01's notebook records fewer loaded examples than the UCI dataset specification; the discrepancy is explicitly noted above and in the lab README.
- Lab 02 is a proposal and group presentation activity, not a software implementation assessment.
- Lab 03 is a small experimental Transformer. Its output quality should be assessed as a learning exercise, not compared with production LLMs.
- Lab 04's dataset and evaluations are small; model-generated or AI-assisted response assessments must not be described as an independent human evaluation.
- Lab 05's document answers depend on the PDFs placed in the knowledge base. Retrieval success, factual correctness, and citation accuracy are separate evaluation concerns.
- Lab 06 requires local Ollama models, environment variables, Google OAuth/API configuration for Google features, and Windows desktop permissions for some tools.
- Secrets, OAuth credentials, and personal `.env` files should not be committed to a public repository.

## Repository structure

```text
PUSL3205_Practical_Portfolio/
│
├── README.md                         # This full portfolio overview
├── Final-Reflection.md               # Individual reflection draft/record
│
├── Lab Sheet 1/                      # Sentiment analysis
├── Lab Sheet 2/                      # FocusMate group product design
├── Lab Sheet 3/                      # Tiny Transformer
├── Lab Sheet 4/                      # LoRA / QLoRA fine-tuning
├── Lab Sheet 5/                      # Multi-PDF RAG assistant
└── Lab Sheet 6/                      # Tool-using agents
```
## Laboratory roadmap

| Lab | Practical focus | Main artefact | Documentation |
|---|---|---|---|
| 01 | Traditional NLP and sentiment classification | BOW / TF-IDF classifiers | [Lab 01 README](Lab%20Sheet%201/README.md) |
| 02 | LLMs in everyday life; product concept | FocusMate concept and group activity | [Lab 02 README](Lab%20Sheet%202/README.md) |
| 03 | Build a Tiny Transformer | Character-level TinyStories model and StoryForge UI | [Lab 03 README](Lab%20Sheet%203/README.md) |
| 04 | Parameter-efficient fine-tuning | LoRA / QLoRA notebook and evaluation records | [Lab 04 README](Lab%20Sheet%204/README.md) |
| 05 | Retrieval-Augmented Generation | Multi-PDF University RAG assistant | [Lab 05 README](Lab%20Sheet%205/README.md) |
| 06 | Tool-using AI agents | Calculator, memory, RAG and integrations | [Lab 06 README](Lab%20Sheet%206/README.md) |
---

<p align="center">
  <strong>PUSL3205 — Large Language Models and Generative AI</strong><br>
  <sub>From NLP foundations to Transformer models, retrieval-grounded generation, and tool-using agents.</sub>
</p>
