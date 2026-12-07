# Explainable AI in Healthcare

This project classifies clinical notes into **Positive**, **Negative**, and **Neutral** categories using TF-IDF and Logistic Regression. It uses **LIME (Local Interpretable Model-agnostic Explanations)** to show which words influenced individual predictions.

## Features

- Clinical text preprocessing
- TF-IDF feature extraction (unigrams and bigrams)
- Logistic Regression classification
- Test accuracy and classification report
- 5-fold cross-validation
- Confusion matrix visualization
- Predictions and class probabilities for new notes
- LIME word-level explanations
- Global model feature weights

## Project Structure

```text
Explainable_AI_Healthcare/
├── experiment8_explainable_ai.py
├── clinical_notes_dataset.csv
├── requirements.txt
└── README.md
```

Keep `clinical_notes_dataset.csv` in the same folder as the Python script.

## Dataset Format

The CSV file must contain these columns:

| Column | Description |
|---|---|
| `Clinical_Note` | Text of the clinical note |
| `Label` | Positive, Negative, or Neutral |

An optional `Note_ID` column is also supported. The included sample dataset contains 90 records, with 30 records per class.

## Requirements

- Python 3.9 or later
- pandas
- numpy
- matplotlib
- scikit-learn
- lime

## Installation

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python experiment8_explainable_ai.py
```

The program prints dataset information, model metrics, predictions, LIME word contributions, and global model weights.

## Generated Files

Running the program creates:

- `confusion_matrix.png`
- `lime_positive.png`
- `lime_negative.png`
- `lime_neutral.png`
- `lime_positive.html`
- `lime_negative.html`
- `lime_neutral.html`

## Methodology

1. **Preprocessing:** Lowercase text and remove special characters and extra spaces.
2. **Feature Extraction:** TF-IDF with unigrams and bigrams.
3. **Classification:** Logistic Regression.
4. **Evaluation:** Stratified train-test split, accuracy, classification report, 5-fold cross-validation, and confusion matrix.
5. **Explainability:** LIME identifies words that support or oppose a prediction.

## Note

This is an educational demonstration using sample clinical notes. It is not a clinically validated diagnostic system and must not be used to make medical decisions. Model results depend on the dataset and train-test split.
