
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from lime.lime_text import LimeTextExplainer


def preprocess(text):
    """Clean clinical note text."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def main():
    # Load dataset (keep CSV in the same folder as this script)
    data = pd.read_csv("clinical_notes_dataset.csv")

    required_columns = {"Clinical_Note", "Label"}
    if not required_columns.issubset(data.columns):
        raise ValueError("CSV must contain Clinical_Note and Label columns.")

    print("EXPLAINABLE AI FOR HEALTHCARE")
    print("=" * 60)
    print("Dataset Shape:", data.shape)
    print("\\nClass Distribution:")
    print(data["Label"].value_counts())
    print("\\nSample Dataset:")
    print(data.head())

    # Text preprocessing
    data["Clean"] = data["Clinical_Note"].apply(preprocess)

    # Prepare features and labels
    X = data["Clean"]
    y = data["Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    # Keep negation words
    stop_words = list(
        ENGLISH_STOP_WORDS - {"no", "not", "nor", "never", "none", "without"}
    )

    # TF-IDF and Logistic Regression pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=stop_words
        )),
        ("clf", LogisticRegression(C=10, max_iter=2000, random_state=7))
    ])

    # Train model
    model.fit(X_train, y_train)
    print("\\nModel Training Completed!")

    # Evaluate model
    y_pred = model.predict(X_test)
    print("\\nMODEL PERFORMANCE")
    print("=" * 60)
    print("Test Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("\\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print("5-Fold CV Accuracy:", round(scores.mean() * 100, 2), "%")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    ).plot(cmap="Blues")
    plt.title("Confusion Matrix - Healthcare Classification")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    # Predict new clinical notes
    new_notes = {
        "Positive": "The patient is recovering well and pain has reduced significantly.",
        "Negative": "Patient developed severe infection and condition is getting worse.",
        "Neutral": "The physician ordered a blood test and scheduled a visit."
    }

    print("\\nNEW CLINICAL NOTE PREDICTIONS")
    print("=" * 60)

    for name, note in new_notes.items():
        clean_note = preprocess(note)
        prediction = model.predict([clean_note])[0]
        probabilities = model.predict_proba([clean_note])[0]
        print("\\nClinical Note:", note)
        print("Predicted Class:", prediction)
        print("Probabilities:")
        for label, probability in zip(model.classes_, probabilities):
            print(label, ":", round(probability * 100, 2), "%")

    # LIME explanations
    explainer = LimeTextExplainer(
        class_names=list(model.classes_), random_state=7
    )

    print("\\nLIME EXPLANATIONS")
    print("=" * 60)

    for name, note in new_notes.items():
        clean_note = preprocess(note)
        probabilities = model.predict_proba([clean_note])[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_class = model.classes_[predicted_index]

        explanation = explainer.explain_instance(
            clean_note,
            model.predict_proba,
            num_features=8,
            num_samples=2000,
            labels=[predicted_index]
        )

        print("\\nNote Type:", name)
        print("Predicted Class:", predicted_class)
        print("\\nImportant Words:")

        for word, weight in explanation.as_list(label=predicted_index):
            effect = "Supports" if weight > 0 else "Opposes"
            print(word, ":", round(weight, 4), "-", effect)

        explanation.as_pyplot_figure(label=predicted_index)
        plt.title("LIME Explanation - " + name)
        plt.tight_layout()
        plt.savefig("lime_" + name.lower() + ".png", dpi=150)
        plt.show()
        explanation.save_to_file("lime_" + name.lower() + ".html")

    # Global model interpretation
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["clf"]
    features = np.array(vectorizer.get_feature_names_out())

    print("\\nGLOBAL MODEL WEIGHTS")
    print("=" * 60)
    for i, label in enumerate(classifier.classes_):
        top_words = np.argsort(classifier.coef_[i])[::-1][:8]
        print(label, ":", ", ".join(features[top_words]))

    print("\\nEXPERIMENT COMPLETED SUCCESSFULLY!")
    print("Generated: Confusion Matrix and LIME Explanations")


if __name__ == "__main__":
    main()
