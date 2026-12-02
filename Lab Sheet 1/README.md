# Lab 01 — Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL3205 — Large Language Models and Generative AI  
**Student:** Ravindu Rajapaksha · **Student ID:** 10965292  
**Academic year:** 2026/2027 · **Environment:** Jupyter Notebook · **Language:** Python

[← Portfolio home](../README.md) · [Next: Lab 02 →](../Lab-02-LLM-Everyday-Life/README.md)

## 1. Laboratory objective

This practical applies basic Natural Language Processing (NLP) and traditional supervised machine learning to classify English review sentences as positive or negative. The workflow covers dataset loading, text cleaning, exploratory analysis, feature extraction, model training, testing and interpretation of classification metrics.

## 2. Dataset

The notebook downloads the **Sentiment Labelled Sentences** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences). The source contains Amazon, IMDb and Yelp review sentences, each labelled as negative (`0`) or positive (`1`).

The current saved notebook run reports the following loaded data:

| Item | Recorded value |
|---|---:|
| Loaded records | **2,748** |
| Positive records | 1,386 |
| Negative records | 1,362 |
| Sources | 3 (Amazon, IMDb, Yelp) |
| Training subset | 2,198 |
| Testing subset | 550 |
| Split | 80/20, stratified, `random_state=42` |

> **Data-quality issue to resolve:** the dataset page describes 3,000 sentences, while the saved notebook output shows 2,748 rows loaded. The difference of 252 rows has not been explained in the supplied artefacts. Re-run the download/loading cell and inspect the per-source row counts before making a claim that all original records were included.

## 3. Tasks and implementation

1. Download and read the three labelled text files using `urllib`, `zipfile` and Pandas.
2. Combine the source files and retain the original source label.
3. Create a `clean_text` column by lowercasing text, expanding selected negative contractions, removing URLs/HTML and non-letter characters, and normalising whitespace.
4. Explore sentiment examples and class distributions.
5. Calculate frequently occurring words while retaining negation words such as `not`, `no`, `nor` and `never` during the word-frequency analysis.
6. Split the dataset into stratified training and test subsets.
7. Create unigram/bigram features with `CountVectorizer` and `TfidfVectorizer` (the TF-IDF configuration uses up to 10,000 features).
8. Train `LogisticRegression` on BOW features and `LinearSVC` on TF-IDF features.
9. Evaluate test predictions and test several manually supplied sentences.
10. Save result tables and a model artifact for later inspection.

**Notebook:** [`sentiment_analysis.ipynb`](notebooks/sentiment_analysis.ipynb)  
**Saved model artifact:** [`sentiment_analysis_model.pkl`](notebooks/sentiment_analysis_model.pkl)

## 4. Results

The recorded test-set metrics are:

| Pipeline | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| BOW + Logistic Regression | 0.8345 | 0.8550 | 0.8087 | 0.8312 |
| TF-IDF + Linear SVM | 0.8345 | 0.8550 | 0.8087 | 0.8312 |

The precision, recall and F1 values shown are the positive-class values from the saved model-comparison CSV. The classification reports and confusion-matrix CSVs are also included in `results/`.

![Lab 01 metric comparison](results/model_metrics_comparison.png)

![Lab 01 confusion matrix](results/confusion_matrix.png)

The saved confusion matrix for each model is:

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 235 | 38 |
| Positive | 53 | 224 |

Both pipelines have the same aggregate scores and confusion-matrix counts on this test split. However, comparison of the saved row-level predictions shows that the two models disagree on **34 of 550 examples**. Therefore, identical summary metrics do not mean that the models made identical predictions.

### Manual sentence check

The saved `new_sentence_predictions.csv` contains six manually supplied examples. Five outputs align with the apparent sentiment of their sentence. One example — “The restaurant was dirty and the staff were unfriendly.” — was predicted as positive, which is a visible false positive and should be discussed as a model limitation.

## 5. Evidence

The repository includes 13 notebook screenshots. Selected examples are shown below.

| Data loading | Sentiment distribution | Word-frequency exploration |
|---|---|---|
| ![Dataset load evidence](screenshots/1.png) | ![Sentiment distribution](screenshots/4.png) | ![Frequent words](screenshots/5.png) |

| Model evaluation | Confusion matrices | Metric comparison |
|---|---|---|
| ![Classification reports](screenshots/9.png) | ![Confusion matrices](screenshots/10.png) | ![Model comparison](screenshots/11.png) |

Supporting files:

- [`model_performance_comparison.csv`](results/model_performance_comparison.csv)
- [`classification_report_bow.csv`](results/classification_report_bow.csv)
- [`classification_report_svm.csv`](results/classification_report_svm.csv)
- [`confusion_matrix_bow.csv`](results/confusion_matrix_bow.csv)
- [`confusion_matrix_svm.csv`](results/confusion_matrix_svm.csv)
- [`new_sentence_predictions.csv`](results/new_sentence_predictions.csv)
- [`test_predictions.csv`](results/test_predictions.csv)

## 6. Observations and limitations

- Text cleaning and vectorisation converted raw review sentences into numerical features suitable for conventional classifiers.
- On the recorded split, both feature/model combinations achieved 83.45% accuracy. The metrics alone do not establish that either combination is superior.
- The two pipelines produced 34 different row-level predictions even though their aggregate confusion-matrix counts were the same.
- A manually supplied negative restaurant review was classified as positive, showing why individual outputs must be inspected alongside aggregate metrics.
- The 2,748-row dataset output does not match the 3,000-row source description. This unresolved data discrepancy limits confidence in claims about full-dataset coverage.
- The experiment uses one train/test split. Further validation with repeated stratified splits or cross-validation would provide a more stable estimate of generalisation.

## 7. Learning outcomes

This activity provided experience with text preprocessing, handling binary sentiment labels, exploratory text analysis, bag-of-words and TF-IDF representations, Logistic Regression, Linear SVM, confusion matrices and classification metrics. It also demonstrated the importance of data validation and qualitative error analysis.

## 8. Reproduction

Create a Python environment, install the dependencies from [`requirements.txt`](requirements.txt), and open and run `notebooks/sentiment_analysis.ipynb`. The notebook downloads the UCI dataset when the ZIP file is not already present. Internet access is therefore required for a fresh run.

---

[← Portfolio home](../README.md) · [Next: Lab 02 →](../Lab-02-LLM-Everyday-Life/README.md)
