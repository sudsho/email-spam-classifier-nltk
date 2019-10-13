"""Evaluation utilities: classification report + confusion matrix."""
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score
)


def evaluate(y_true, y_pred):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_spam": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_spam": float(recall_score(y_true, y_pred, pos_label=1)),
        "f1_spam": float(f1_score(y_true, y_pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, target_names=["ham", "spam"]),
    }
    return out


def print_report(metrics):
    print("accuracy:    {:.4f}".format(metrics["accuracy"]))
    print("precision:   {:.4f}".format(metrics["precision_spam"]))
    print("recall:      {:.4f}".format(metrics["recall_spam"]))
    print("f1:          {:.4f}".format(metrics["f1_spam"]))
    print("confusion matrix [ham,spam]:")
    print("  ", metrics["confusion_matrix"])
    print(metrics["report"])
