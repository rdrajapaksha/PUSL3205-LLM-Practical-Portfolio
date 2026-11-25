# Final Reflection – PUSL3205: Large Language Models and Generative AI

**Student Name:** Ravindu Rajapaksha  
**Student ID:** 10965292  
**Module:** PUSL3205 – Large Language Models and Generative AI

## 1. Introduction

The PUSL3205 laboratory sessions provided me with an opportunity to explore the practical applications of Machine Learning, Natural Language Processing (NLP), Transformer architectures, Large Language Models (LLMs), fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents.

During these practical activities, I gradually developed my understanding of how different AI technologies can be used to build intelligent applications. Starting with a traditional sentiment classification model, I progressed towards implementing a Transformer language model, adapting a pretrained LLM, developing a document-based RAG system, and connecting an AI model with external tools.

These experiences helped me understand that developing an effective AI application involves more than simply training a model or generating responses. It also requires proper data preparation, performance evaluation, testing, security considerations, and an understanding of the limitations of AI-generated outputs.

## 2. Reflection on Individual Laboratory Activities

### Lab sheet 01 – Machine Learning and Sentiment Analysis


The first laboratory introduced me to the fundamental stages of a Machine Learning-based NLP project. I developed a sentiment analysis classifier using the IMDB portion of the Sentiment Labelled Sentences dataset.

The implementation involved preparing and cleaning text data, analysing frequently occurring words, transforming textual information into numerical representations using the Bag of Words technique, and training a Logistic Regression classification model.

The model achieved an accuracy of **71.33%** on the test dataset. I also evaluated its performance using precision, recall, F1-score, and a confusion matrix. This helped me understand how different evaluation measures provide a more complete picture of a model's performance.

When testing the classifier with additional sentences, I noticed that it did not always correctly interpret sentences containing mixed opinions or more complex expressions. This highlighted one of the main weaknesses of traditional Bag of Words approaches: they focus mainly on word frequency and do not effectively capture sentence structure or contextual meaning.

Overall, this laboratory strengthened my understanding of the basic NLP development process, particularly data preprocessing, feature extraction, model training, and performance evaluation.

### Lab sheet 02 – LLMs in Everyday Life: FocusMate


For the second laboratory, my group worked on an AI-based concept called **FocusMate**, designed to support students in managing their concentration and reducing distractions during study sessions.

Our proposed solution combined several technologies, including a mobile application, a smart headset, and an eye-tracking camera. We explored how different AI techniques could contribute to the system. For example, NLP could be used to identify and prioritise notifications, computer vision could analyse visual attention patterns, and Machine Learning could help identify individual study habits. Recommendation techniques and an optional LLM-based assistant were also considered as supporting features.

One of the main lessons I gained from this activity was how to identify a real-world problem and select suitable AI technologies to address it. Rather than focusing only on the technical implementation of individual models, I had to consider how multiple technologies could be combined to create a useful application.

The activity also encouraged me to think about the possible risks and limitations of the proposed system. These included privacy concerns associated with camera usage, incorrect attention estimates, notification classification errors, hardware expenses, and accessibility. I realised that features involving personal monitoring should include clear user consent and appropriate privacy protections.

Although FocusMate was developed as a proposed system concept rather than a fully implemented and experimentally evaluated application, the activity helped me understand the importance of problem identification, solution design, and responsible AI development.

### Lab sheet 03 – Developing a Tiny Transformer Language Model


The third laboratory provided practical experience in understanding and implementing the internal architecture of a Transformer language model. Using PyTorch and a subset of the TinyStories dataset, I developed a small decoder-style, character-level language model.

The implementation covered several important Transformer components, including character tokenisation, token embeddings, positional embeddings, causal masked self-attention, multi-head attention, feed-forward networks, residual connections, and layer normalisation.

The model was trained to predict the next character based on the previously generated sequence. During evaluation, the model achieved a validation loss of **0.7600**, validation perplexity of **2.138**, and validation bits per character of **1.097**.

I also experimented with different model configurations, including variations in the number of layers, attention heads, and training duration. In addition, I explored text generation techniques using temperature settings and top-k sampling to observe how they influenced the generated outputs.

This laboratory was particularly valuable because it helped me move beyond the theoretical explanation of Transformer architectures and understand how their components work together during training and text generation.

However, the generated stories were not always meaningful. Some outputs contained spelling mistakes, repeated phrases, and inconsistencies in the story structure. I also recognised that the experimental comparisons should be interpreted with care because the configurations were tested using individual runs, and some experiments involved changes to multiple settings.

As a result, I learned that model performance should be assessed through systematic experiments rather than relying on a small number of training results.

### Lab sheet 04 – Fine-Tuning an LLM using LoRA


In the fourth laboratory, I explored how a pretrained Large Language Model can be adapted for a specialised task through parameter-efficient fine-tuning.

I selected **Qwen/Qwen2.5-0.5B-Instruct** and adapted it for a fictional computer-shop customer support environment named TechZone Computers. For this purpose, I prepared a dataset containing 50 question-and-answer examples and used the PEFT and TRL libraries to configure and perform supervised fine-tuning with LoRA.

One important result was that the LoRA configuration enabled **4,399,104 trainable parameters**, representing approximately **0.8826%** of the model parameters after applying the adapters. This demonstrated how LoRA can reduce the number of parameters that need to be updated during model adaptation.

To evaluate the fine-tuned model, I compared its responses with those of the original pretrained model using five held-out questions. The fine-tuned model achieved a ROUGE-L F1 score of **0.3586**, while the original model achieved **0.0924**. Both models recorded an Exact Match score of zero.

Although the fine-tuned model produced more relevant responses for some domain-specific questions, manual inspection revealed that it could still generate unsupported information. Examples included an incorrect cancellation period and inaccurate laptop pricing and currency details.

This experiment helped me understand that improving a model's similarity to reference answers does not necessarily mean that its responses are factually correct. I also learned that automatic evaluation metrics should be supported by manual inspection, particularly when evaluating applications that provide product information or customer support.

The practical implementation focused on standard LoRA fine-tuning. QLoRA was explored as a related technique but was not implemented in this laboratory.

### Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline


The fifth laboratory focused on developing a University AI Assistant using a Retrieval-Augmented Generation architecture. The main purpose of this application was to allow users to ask questions about university-related information contained in PDF documents.

I implemented a document-processing workflow that extracts text from PDF files, divides the extracted content into smaller chunks, generates embeddings, and stores them in ChromaDB. When a user submits a question, the system retrieves relevant passages and uses a CrossEncoder model to rerank the retrieved results before passing the selected context to a locally hosted LLM through Ollama.

Through this implementation, I gained a clearer understanding of how the individual components of a RAG architecture contribute to generating responses based on external knowledge.

The practical tests demonstrated that the assistant could answer certain questions using information from the indexed university documents and display details about the retrieved sources. I also tested a question for which the required information was unavailable in the retrieved content, and the system abstained from providing an answer.

However, the testing process identified several limitations. For example, the assistant generated an incomplete response when asked about available modules. Other identified limitations included incomplete retrieval coverage, restrictions on the number of chunks passed to the language model, difficulties processing scanned PDFs without OCR, limited conversational context, and the lack of automated citation verification.

This laboratory showed me that connecting an LLM to external documents can improve access to relevant information, but the quality of the final response still depends heavily on the information retrieved. Even when a generated answer appears relevant, it may omit important details from the original documents.

### Lab 06 – Building a Tool-Using AI Agent with Ollama


The final laboratory extended my understanding of LLM applications by introducing the development of a tool-using AI agent. I used a locally hosted **llama3.2:3b** model and implemented several features to allow it to interact with external functions and services.

The laboratory was completed through four main sections:

**Part A – Tool Integration:** I connected the language model with several Python-based tools, including a calculator, date and time functions, Notepad, file search, file creation, and system-information utilities. This demonstrated how an LLM can select and use external functions instead of relying entirely on generated text.

**Part B – Persistent Memory:** I implemented a memory mechanism using SQLite. I tested the storage and retrieval of information and confirmed that the stored information remained available even after restarting the application.

**Part C – RAG Integration:** I connected the previously developed University AI Assistant from Lab 05 to the agent. This allowed the agent to retrieve information from the existing university knowledge base when responding to related questions.

**Part D – Google Calendar Integration:** I integrated Google Calendar using OAuth 2.0 authentication. The agent was able to retrieve schedule information and create calendar events after receiving user confirmation.

This laboratory helped me understand the difference between a basic conversational language model and an AI agent that can interact with external tools. I gained practical experience in handling tool definitions, arguments, function execution, returned results, and possible errors.

The SQLite implementation demonstrated the importance of persistent information storage, while the Google Calendar integration introduced important concepts relating to authentication, access permissions, and user approval before performing external actions.

I also understood the value of reusing previously developed components. By connecting the RAG system from Lab 05 instead of rebuilding it, I could extend the functionality of the existing application. However, the integration also demonstrated that limitations in the original retrieval system could affect the responses generated by the agent.

Overall, this laboratory provided a practical introduction to developing more interactive AI applications that combine language models, tools, databases, and external services.

## 3. Overall Knowledge and Technical Skills Developed

Completing the six laboratory activities helped me develop practical knowledge across several areas of Artificial Intelligence and software development.

**Machine Learning and Natural Language Processing:** I gained experience in text preprocessing, feature extraction, classification algorithms, and the interpretation of evaluation metrics.

**Transformer Models:** I developed a better understanding of tokenisation, embeddings, positional information, causal attention mechanisms, Transformer components, and language generation.

**LLM Fine-Tuning:** I learned how to prepare domain-specific datasets, configure LoRA adapters, use supervised fine-tuning frameworks, and compare model performance.

**Retrieval-Augmented Generation:** I gained experience in processing PDF documents, creating embeddings, managing vector databases, retrieving relevant information, reranking passages, and generating context-based answers.

**AI Agents and Tool Integration:** I learned how language models can interact with Python functions, local databases, file systems, and external services to perform tasks beyond ordinary text generation.

**Software Development and Integration:** I improved my practical experience with Python, PyTorch, Hugging Face libraries, ChromaDB, Ollama, SQLite, APIs, Streamlit, Jupyter notebooks, and Git/GitHub.

**Testing and Performance Evaluation:** I developed a better understanding of using quantitative metrics, test cases, manual inspection, and output verification to identify the strengths and weaknesses of AI applications.

Another important outcome was understanding how these technologies are connected. Traditional Machine Learning models can perform specific prediction tasks, Transformer models learn patterns in language, fine-tuning adapts pretrained models to specialised requirements, RAG connects models with external knowledge, and AI agents provide additional capabilities through tool integration.

## 4. Challenges Faced and Important Lessons Learned

Throughout the laboratory sessions, I encountered several technical challenges. These included configuring Python environments, resolving library dependency issues, handling model compatibility, preparing datasets, managing computational resources, improving document retrieval, and configuring API authentication.

Solving these problems improved my ability to investigate technical errors and approach development issues systematically. I learned to check the active Python environment, verify installed packages, test individual components, and examine outputs before considering an implementation complete.

I also became more aware of the importance of software security. In particular, the practical work involving external services highlighted the need to protect API credentials, OAuth tokens, and other sensitive configuration details when maintaining projects or publishing code on GitHub.

One of the most significant lessons across the laboratories was that an application running successfully does not necessarily mean that its AI-generated results are reliable. A trained model can still produce inaccurate predictions, a RAG system may retrieve incomplete information, and an AI agent may execute a tool correctly while using information that is not fully accurate.

Therefore, I learned that AI development should include both technical testing and careful evaluation of the actual outputs. Understanding limitations, identifying possible risks, and improving system reliability are essential parts of building useful AI applications.

## 5. Conclusion

The PUSL3205 Large Language Models and Generative AI module provided me with valuable practical experience in developing and evaluating different types of AI-powered applications.

Across the six laboratories, I progressed from implementing a traditional sentiment classification model to building a Transformer language model, performing LoRA-based fine-tuning, developing a RAG pipeline, and integrating an LLM with external tools and services.

These activities helped me connect theoretical concepts with practical implementation and understand how different AI technologies can be combined to solve real-world problems.

The most important lesson I gained is that the quality of an AI application depends on more than the language model itself. Reliable data, appropriate model architecture, effective retrieval, systematic evaluation, secure integration, and responsible user interaction all play important roles in the development process.

Although the implemented systems had certain limitations, identifying those limitations provided useful learning opportunities and helped me recognise areas that require further improvement.

Overall, this module has strengthened my technical foundation in Machine Learning, NLP, and Generative AI. The knowledge and experience gained through these laboratory activities will be valuable for my future academic work and for developing more advanced AI-based applications.

## 6. Related Laboratory Documentation

The following links provide access to the individual laboratory documentation, including implementation details, source code, practical results, and supporting screenshots.

1. [Lab 01 – Machine Learning and Sentiment Analysis](./Lab Sheet 1/README.md)
2. [Lab 02 – LLMs in Everyday Life: FocusMate](./Lab Sheet 2/README.md)
3. [Lab 03 – Developing a Tiny Transformer Language Model](./Lab Sheet 3/README.md)
4. [Lab 04 – Fine-Tuning an LLM using LoRA](./Lab Sheet 4/README.md)
5. [Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline](./Lab Sheet 5/README.md)
6. [Lab 06 – Building a Tool-Using AI Agent with Ollama](./Lab Sheet 6/README.md)
