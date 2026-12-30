"""Rebuild the offline dashboard with held-out scores for every sample."""
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score

root = Path(__file__).resolve().parent
data = load_breast_cancer()
X, y = data.data, (data.target == 0).astype(int)  # malignant is positive
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
models = {
    "Logistic regression": LogisticRegression(max_iter=2000),
    "Neural network": MLPClassifier(hidden_layer_sizes=(16, 8), solver="lbfgs",
                                    alpha=1, random_state=42, max_iter=2000)
}
results = {}
for name, model in models.items():
    # Fit scaling separately inside each training fold.
    scores = cross_val_predict(make_pipeline(StandardScaler(), model), X, y,
                               cv=folds, method="predict_proba")[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, scores >= .5).ravel()
    auc = roc_auc_score(y, scores)
    assert len(scores) == 569 and np.all((0 <= scores) & (scores <= 1))
    assert tp + fn == 212 and tn + fp == 357
    print(name, f"AUC {auc:.4f}, TP {tp}, FN {fn}, FP {fp}, TN {tn}")
    results[name] = dict(scores=scores.tolist(), auc=auc)
payload = json.dumps(dict(labels=y.tolist(), models=results))
(root / "index.html").write_text((root / "template.html").read_text(encoding="utf8")
                                .replace("DATA_HERE", payload), encoding="utf8")
