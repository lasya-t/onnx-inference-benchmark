"""Train a few scikit-learn models on tabular data and convert each to ONNX."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FEATURES = 30


def data(n: int = 40_000, seed: int = 0):
    X, y = make_classification(n, N_FEATURES, n_informative=12, n_redundant=6, weights=[0.9], flip_y=0.02,
                               class_sep=0.8, random_state=seed)
    X = X * np.random.default_rng(seed).uniform(1, 500, N_FEATURES)  # features on very different scales
    return train_test_split(X, y, test_size=0.25, random_state=seed)


def build() -> dict:
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=0),
        "gbm": GradientBoostingClassifier(n_estimators=200, max_depth=3, subsample=0.8, random_state=0),
    }


def hist_gbm() -> HistGradientBoostingClassifier:
    """Kept to show the conversion failure; see the README."""
    return HistGradientBoostingClassifier(max_iter=300, random_state=0)


def convert(model, X_sample: np.ndarray, zipmap: bool = False) -> bytes:
    """ONNX graph taking float32 rows. zipmap=False returns probabilities as a plain tensor, not a list of dicts."""
    opts = {id(model): {"zipmap": zipmap}} if not zipmap else None
    if not zipmap and hasattr(model, "steps"):
        opts = {id(model.steps[-1][1]): {"zipmap": False}}
    return to_onnx(model, X_sample[:1].astype(np.float32), options=opts, target_opset=17).SerializeToString()


def session(onx: bytes, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(onx, so, providers=["CPUExecutionProvider"])


def onnx_proba(sess: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: X.astype(np.float32)})
    probs = out[1]
    if isinstance(probs, list):  # zipmap output: one dict per row
        probs = np.array([[d[0], d[1]] for d in probs])
    return np.asarray(probs)[:, 1]
