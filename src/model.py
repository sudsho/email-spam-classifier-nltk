"""Model factory."""
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression


def build_model(model_type="multinomial_nb", alpha=0.1, logreg_c=1.0, **_unused):
    if model_type == "multinomial_nb":
        return MultinomialNB(alpha=alpha)
    if model_type == "logreg":
        return LogisticRegression(C=logreg_c, solver="liblinear")
    raise ValueError("unknown model type: " + str(model_type))
