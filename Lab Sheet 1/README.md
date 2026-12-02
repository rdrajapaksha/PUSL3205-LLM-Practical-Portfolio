# Lab 01 – Sentiment Analysis Using Traditional Machine Learning

## PUSL3205 – Large Language Models and Generative AI

**Student Name:** Ravindu Rajapaksha  
**Student ID:** 10965292  
**Module:** PUSL3205 – Large Language Models and Generative AI
**Academic Year:** 2026/2027  
**Laboratory Number:** Lab 01  
**Laboratory Topic:** Sentiment Analysis Using Traditional Machine Learning  
**Programming Language:** Python  
**Development Environment:** Jupyter Notebook  
**Dataset:** UCI Sentiment Labelled Sentences  
**Machine Learning Techniques:** Logistic Regression and Linear Support Vector Machine (SVM)

---

# 1. Introduction

Sentiment Analysis is a Natural Language Processing (NLP) technique used to identify and classify the emotional tone or opinion expressed in textual data. It is commonly applied in areas such as product review analysis, customer feedback analysis, movie reviews, and social media monitoring.

The purpose of this practical session was to develop a basic sentiment classification system using traditional machine learning techniques. The practical focused on understanding how raw textual data can be transformed into numerical representations and used to train machine learning classification models.

The implementation followed a complete NLP workflow, beginning with dataset collection and text preprocessing, followed by exploratory text analysis, feature extraction, machine learning model training, and performance evaluation.

Two machine learning approaches were implemented and compared:

- Bag of Words (BOW) with Logistic Regression.
- TF-IDF with Linear Support Vector Machine (SVM).

The models were evaluated using Accuracy, Precision, Recall, and F1-score. Finally, the selected model was tested using new sentences that were not part of the training dataset.

# 2. Laboratory Objectives

The main objectives of this practical session were:

1. To understand the fundamentals of Natural Language Processing.
2. To download and load a real-world sentiment-labelled text dataset.
3. To perform basic text preprocessing operations.
4. To explore positive and negative textual data.
5. To identify frequently occurring words in reviews.
6. To understand Bag of Words and TF-IDF feature extraction techniques.
7. To divide the dataset into training and testing subsets.
8. To implement traditional machine learning classification algorithms.
9. To evaluate and compare the performance of different machine learning models.
10. To predict sentiment labels for previously unseen sentences.

# 3. Dataset Description

## 3.1 Dataset Source

The dataset used in this practical was the **Sentiment Labelled Sentences Dataset**, obtained from the UCI Machine Learning Repository.

Dataset Link:

https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

The dataset contains sentences extracted from three different online review sources:

- Amazon – Product reviews.
- IMDb – Movie reviews.
- Yelp – Restaurant reviews.

### 1. Dataset Loading and Preview
![Dataset Preview](Screenshots/01-dataset-loading-and-preview.png)

Each sentence is associated with a binary sentiment label.

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Positive |

The original UCI dataset specification contains 3,000 labelled sentences, with 1,000 sentences from each source and 500 examples per sentiment class within each source.

## 3.2 Dataset Structure

The dataset was loaded into a Pandas DataFrame and organised using the following columns:

| Column | Description |
|---|---|
| text | Original review sentence |
| label | Numerical sentiment label |
| source | Original dataset source |
| sentiment | Readable sentiment category |

The `sentiment` column was created by mapping numerical labels to their corresponding categories.

## 3.3 Dataset Statistics

The actual dataset-loading execution produced the following results:

| Dataset Information | Actual Result |
|---|---:|
| Total Loaded Reviews | 2,748 |
| Positive Reviews | 1,386 |
| Negative Reviews | 1,362 |
| Number of Sentiment Classes | 2 |
| Number of Sources | 3 |

**Dataset validation note:** The current notebook execution loaded 2,748 records instead of the 3,000 records documented by UCI. This difference has not yet been explained. The dataset loading process and individual source file counts should be checked before final submission. The above figures represent the actual notebook output, not the original dataset's documented size.

# 4. Tools and Technologies

The following tools and Python libraries were used during the implementation.

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Development environment |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| NLTK | Natural Language Processing support |
| Regular Expressions (re) | Text cleaning operations |
| Scikit-learn | Feature extraction and machine learning |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Collections | Word frequency analysis |
| Zipfile | Reading dataset files |
| urllib | Dataset downloading |
| Joblib | Model saving |

# 5. Tasks and Implementation

## 5.1 Dataset Downloading and Loading

The first implementation step involved downloading the UCI sentiment-labelled dataset.

The downloaded ZIP archive contained three separate text files corresponding to Amazon, IMDb, and Yelp.

Each file was loaded using Pandas. The individual datasets were then combined into a single DataFrame using the concatenation operation.

A source column was included to retain information about the original review platform.

The dataset was inspected using functions such as:

- `head()`
- `info()`
- `shape`
- `isnull().sum()`
- `value_counts()`

This step helped identify the dataset structure, number of records, sentiment distribution, and missing values.

## 5.2 Text Preprocessing

Text preprocessing was performed to standardise the raw sentences and reduce unnecessary textual variations.

A custom preprocessing function was developed using Python regular expressions.

The following preprocessing operations were applied:

**1. Lowercase Conversion**

All text was converted into lowercase characters to maintain consistency.

**2. Punctuation and Special Character Removal**

Unnecessary punctuation and special characters were removed to simplify the textual representation.

**3. URL and HTML Removal**

URLs and HTML tags were removed from the text.

**4. Whitespace Removal**

Extra spaces and unnecessary whitespace were removed.

**5. Text Normalisation**

Common negative contractions were normalised where applicable to preserve important sentiment information.

A new column named `clean_text` was created to store the preprocessed sentences while maintaining the original text in the `text` column.

The original and cleaned sentences were compared to observe the effect of preprocessing.

## 5.3 Exploratory Text Data Analysis

Exploratory analysis was performed to understand the characteristics of positive and negative reviews.

Positive and negative sentences were selected separately to examine their textual patterns.

The following activities were performed:

- Displaying positive review examples.
- Displaying negative review examples.
- Examining the distribution of sentiment labels.
- Identifying frequently occurring words.
- Comparing positive and negative word frequencies.

NLTK English stopwords were used during word-frequency exploration. Important negative words such as "not", "no", and "never" were retained because they can influence sentiment classification.

Bar charts were generated using Matplotlib and Seaborn to visualise the most frequently occurring words and compare word distributions between sentiment classes.

These visualisations provided an overview of the vocabulary patterns present in the dataset.


### 3. Text Preprocessing
![Text Preprocessing](Screenshots/03-text-preprocessing-preview.png)

## 5.4 Dataset Splitting

The dataset was divided into training and testing subsets using Scikit-learn's `train_test_split()` function.

The following configuration was used:

| Parameter | Value |
|---|---|
| Training Percentage | 80% |
| Testing Percentage | 20% |
| Random State | 42 |
| Stratification | Enabled |

The `stratify=y` parameter was used to maintain approximately the same class proportions in both subsets.

Based on the 2,748 loaded records, the split produced:

| Dataset Subset | Number of Records |
|---|---:|
| Training Dataset | 2,198 |
| Testing Dataset | 550 |
| Total | 2,748 |

## 5.5 Bag of Words (BOW) Feature Extraction

The Bag of Words technique was implemented using Scikit-learn's `CountVectorizer`.

BOW converts textual sentences into numerical feature vectors based on the occurrence frequency of words.

The implementation used:

- `CountVectorizer()`
- Unigram and bigram features through `ngram_range=(1, 2)`.

The vectorizer was fitted using the training dataset and subsequently applied to the testing dataset.

This produced numerical representations suitable for machine learning classification.

## 5.6 TF-IDF Feature Extraction

Term Frequency–Inverse Document Frequency (TF-IDF) was implemented using Scikit-learn's `TfidfVectorizer`.

Unlike basic word counting, TF-IDF assigns weights to words based on their frequency within a sentence and their distribution across the document collection.

The following configuration was used:

- `TfidfVectorizer()`
- Unigram and bigram features.
- Maximum feature limit of 10,000.

The vectorizer was fitted on the training data and then used to transform the testing data.

The resulting numerical feature vectors were used by the SVM classification model.

## 5.7 Machine Learning Model Development

Two traditional machine learning classification models were implemented.

### Model 1: Logistic Regression with BOW

The first model used Bag of Words features with Logistic Regression.

Logistic Regression is a supervised learning algorithm commonly used for binary classification problems.

It learns relationships between numerical input features and target labels to estimate the probability of a class.

The model was trained using the BOW training features.

The following configuration was used:

- Model: Logistic Regression
- Feature Extraction: Bag of Words
- Maximum Iterations: 1,000
- Random State: 42

### Model 2: Linear SVM with TF-IDF

The second model used TF-IDF features with a Linear Support Vector Machine.

Linear SVM is a supervised classification algorithm that attempts to identify an optimal decision boundary between different classes.

The model was trained using TF-IDF numerical features.

The following configuration was used:

- Model: Linear Support Vector Machine (LinearSVC)
- Feature Extraction: TF-IDF
- Random State: 42
- Maximum Iterations: 5,000

Both trained models were used to generate predictions on the same testing dataset.

# 6. Model Evaluation

The models were evaluated using four standard classification performance metrics.

## 6.1 Evaluation Metrics

**Accuracy**

Accuracy measures the proportion of correctly classified predictions among all testing examples.

**Precision**

Precision measures how many of the sentences predicted as positive were actually positive.

**Recall**

Recall measures how many of the actual positive sentences were correctly identified.

**F1-score**

F1-score is the harmonic mean of Precision and Recall. It provides a combined measure of these two metrics.

These metrics were calculated using Scikit-learn's evaluation functions.

## 6.2 Performance Comparison

The following table shows the actual evaluation results obtained from the notebook execution.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| BOW + Logistic Regression | 0.8345 | 0.8550 | 0.8087 | 0.8312 |
| TF-IDF + Linear SVM | 0.8345 | 0.8550 | 0.8087 | 0.8312 |

Both models achieved the same reported performance scores.

The accuracy of 0.8345 indicates that approximately 83.45% of the testing sentences were classified correctly.

The reported Precision of 0.8550, Recall of 0.8087, and F1-score of 0.8312 correspond to the positive class under Scikit-learn's default binary averaging configuration.

## 6.3 Classification Report

The classification report provided class-specific evaluation results.

### BOW + Logistic Regression

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.82 | 0.86 | 0.84 | 273 |
| Positive | 0.85 | 0.81 | 0.83 | 277 |
| Accuracy | - | - | 0.83 | 550 |
| Macro Average | 0.84 | 0.83 | 0.83 | 550 |
| Weighted Average | 0.84 | 0.83 | 0.83 | 550 |

### TF-IDF + Linear SVM

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.82 | 0.86 | 0.84 | 273 |
| Positive | 0.85 | 0.81 | 0.83 | 277 |
| Accuracy | - | - | 0.83 | 550 |
| Macro Average | 0.84 | 0.83 | 0.83 | 550 |
| Weighted Average | 0.84 | 0.83 | 0.83 | 550 |

The classification reports indicate that both models achieved similar performance for the negative and positive classes.

## 6.4 Confusion Matrix

Confusion matrices were generated for both models to examine the relationship between actual and predicted sentiment labels.

The confusion matrices were visualised using Seaborn heatmaps.

They were used to examine:

- Correctly predicted negative sentences.
- Incorrectly predicted negative sentences.
- Correctly predicted positive sentences.
- Incorrectly predicted positive sentences.

The confusion matrices provide additional information about classification errors that cannot be understood from accuracy alone.

The corresponding notebook outputs are included as supporting evidence.

## 6.5 Model Comparison and Selection

The evaluation results showed that both models achieved identical reported Accuracy, Precision, Recall, and F1-score values.

The notebook's automatic selection process selected BOW + Logistic Regression because it appeared first in the results table when the maximum F1-score was selected.

However, the results do not demonstrate that Logistic Regression outperformed Linear SVM.

Therefore, BOW + Logistic Regression was retained as the selected model for the subsequent demonstration, while both models were recognised as having equivalent reported evaluation performance.

Further experiments with different vectorisation settings, hyperparameters, and evaluation splits could provide additional information about their relative performance.

### 6. Positive vs Negative Word Analysis
![Word Analysis](Screenshots/06-positive-vs-negative-word-analysis.png)

# 7. Testing with New Sentences

After model training and evaluation, the selected model was tested using newly created English sentences.

These sentences were not part of the original training and testing subsets.

The same text preprocessing function was applied to the new sentences before feature extraction.

The trained vectorizer converted the cleaned sentences into numerical feature representations.

The selected machine learning model then predicted the sentiment class.

The predictions were converted into readable categories:

- Positive
- Negative

The notebook displayed the following information:

- Original sentence.
- Cleaned sentence.
- Predicted sentiment.

This experiment demonstrated how the trained classification pipeline can be used to analyse previously unseen textual input.

The actual prediction examples and outputs can be viewed in the Jupyter Notebook and supporting screenshots.

# 8. Key Observations

The following observations were identified from the practical implementation:

1. Text preprocessing helped standardise the sentences by removing unnecessary characters, punctuation, and extra whitespace.

2. Exploratory text analysis provided an understanding of the vocabulary patterns present in positive and negative reviews.

3. Bag of Words and TF-IDF successfully transformed textual data into numerical feature representations.

4. Logistic Regression and Linear SVM were both successfully trained using their respective feature extraction techniques.

5. Both machine learning pipelines achieved an accuracy of 83.45% on the reported testing split.

6. Both models achieved the same reported Precision, Recall, and F1-score values.

7. The classification reports showed similar performance across positive and negative sentiment classes.

8. Testing new sentences demonstrated that the trained pipeline could generate sentiment predictions for previously unseen textual input.

9. The experiment highlighted that different feature extraction and machine learning combinations may produce similar evaluation results on a particular dataset split.

10. The dataset-loading process requires further validation because the actual loaded record count was lower than the official UCI dataset specification.

# 9. Challenges and Limitations

Although the practical implementation was completed, several limitations were identified.

**Dataset Size and Validation**

The notebook loaded 2,748 records instead of the 3,000 instances specified by UCI. The reason for this difference needs to be investigated before treating the experiment as fully reproducible.

**Limited Sentiment Categories**

The dataset contains only positive and negative labels. Neutral or mixed sentiment categories were not included.

**Limited Contextual Understanding**

BOW and TF-IDF represent sentences using word-frequency and weighting information. They do not understand language context in the same way as contextual language models.

**Sarcasm and Ambiguity**

Traditional machine learning models may struggle with sarcasm, implied meanings, context-dependent opinions, and ambiguous sentences.

**Domain Limitations**

The dataset covers Amazon, IMDb, and Yelp reviews. Results may not represent performance on every type of text, such as social media discussions or formal documents.

**Evaluation Limitations**

The experiment used one stratified random train/test split. Additional experiments, such as cross-validation and source-based testing, would help evaluate model generalisation more thoroughly.

# 10. Learning Outcomes

Through this practical session, I developed practical knowledge and understanding of several foundational NLP and machine learning techniques.

The main learning outcomes were:

- Understanding how text datasets can be collected, loaded, and explored using Python.
- Learning how to preprocess raw textual data.
- Understanding the importance of text cleaning in NLP workflows.
- Learning how to identify frequently occurring words using NLTK.
- Understanding the difference between Bag of Words and TF-IDF.
- Learning how to convert textual information into numerical feature vectors.
- Understanding supervised machine learning classification.
- Implementing Logistic Regression and Linear SVM.
- Evaluating classification performance using Accuracy, Precision, Recall, and F1-score.
- Interpreting classification reports and confusion matrices.
- Testing trained machine learning models with new textual inputs.
- Developing an understanding of the strengths and limitations of traditional NLP techniques.

Overall, this practical provided a foundation for understanding how traditional machine learning methods can be applied to natural language processing tasks. It also established useful background knowledge for later laboratory activities involving transformer-based models and large language models.

# 11. Conclusion

This practical session successfully demonstrated the implementation of a traditional machine learning-based sentiment analysis pipeline using Python.

The workflow covered dataset loading, text preprocessing, exploratory analysis, feature extraction, model training, evaluation, and prediction on new sentences.

Two classification approaches were implemented: BOW with Logistic Regression and TF-IDF with Linear SVM.

Both approaches achieved the same reported accuracy of 83.45% and an F1-score of 0.8312.

The results demonstrated that traditional machine learning techniques can provide a useful baseline for binary sentiment classification. However, these techniques have limitations in understanding context, sarcasm, and complex language expressions.

The practical strengthened my understanding of foundational NLP techniques and provided useful experience in developing and evaluating text classification systems.
