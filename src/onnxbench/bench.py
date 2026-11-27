"""Latency, throughput, size and agreement: scikit-learn against onnxruntime on the same models."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from onnxbench.models import convert, onnx_proba, session


def _timed(fn, reps: int) -> np.ndarray:
    fn()  # warm up
    out = np.empty(reps)
    for i in range(reps):
        t = time.perf_counter()
        fn()
        out[i] = time.perf_counter() - t
    return out


def single_row(model, sess, X, reps: int = 1500) -> dict:
    """One request at a time, the way an API serves them."""
    rows = [X[i:i + 1] for i in range(reps)]
    it = iter(range(10**9))
    sk = _timed(lambda: model.predict_proba(rows[next(it) % reps]), reps)
    rows32 = [r.astype(np.float32) for r in rows]
    name = sess.get_inputs()[0].name
    it2 = iter(range(10**9))
    ox = _timed(lambda: sess.run(None, {name: rows32[next(it2) % reps]}), reps)
    return {"sklearn_p50_us": round(np.median(sk) * 1e6), "sklearn_p99_us": round(np.quantile(sk, .99) * 1e6),
            "onnx_p50_us": round(np.median(ox) * 1e6), "onnx_p99_us": round(np.quantile(ox, .99) * 1e6),
            "p50_speedup": round(np.median(sk) / np.median(ox), 1)}


def batch(model, sess, X, size: int, reps: int = 5) -> dict:
    Xb = X[:size]
    sk = np.median(_timed(lambda: model.predict_proba(Xb), reps))
    ox = np.median(_timed(lambda: onnx_proba(sess, Xb), reps))
    return {"batch": size, "sklearn_rows_per_s": round(size / sk), "onnx_rows_per_s": round(size / ox),
            "speedup": round(sk / ox, 1)}


def agreement(model, sess, X, y) -> dict:
    p_sk, p_ox = model.predict_proba(X)[:, 1], onnx_proba(sess, X)
    return {"max_abs_prob_diff": float(f"{np.abs(p_sk - p_ox).max():.2e}"),
            "decisions_flipped_at_0.5": int(((p_sk >= .5) != (p_ox >= .5)).sum()),
            "auc_sklearn": round(roc_auc_score(y, p_sk), 4), "auc_onnx": round(roc_auc_score(y, p_ox), 4)}


def sizes(model, onx: bytes) -> dict:
    return {"pickle_kb": len(pickle.dumps(model)) // 1024, "onnx_kb": len(onx) // 1024}


def epoch_seconds_check(n: int = 20_000, seed: int = 1) -> pd.DataFrame:
    """ONNX tree ensembles compare in float32, which keeps about 7 significant digits. A Unix timestamp has 10,
    so near 1.7e9 float32 can only step in 128-second increments. I expected rows near a split to land on the
    wrong side after conversion. They don't: scikit-learn trees also cast X to float32 before splitting, so both
    round the same way. Kept as a check."""
    rng = np.random.default_rng(seed)
    ts = rng.uniform(1.70e9, 1.70e9 + 3 * 86_400, n).round()  # signup time, three days of seconds
    other = rng.normal(0, 1, (n, 3))
    # a promo abuse wave: accounts created in a 40-minute window are risky
    y = ((ts > 1.70e9 + 86_400) & (ts < 1.70e9 + 86_400 + 2_400)) | (rng.random(n) < 0.03)
    rows = []
    for label, feat in (("raw epoch seconds", ts), ("seconds since start of data", ts - 1.70e9)):
        X = np.column_stack([feat, other])
        m = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=0).fit(X, y)
        p_sk, p_ox = m.predict_proba(X)[:, 1], onnx_proba(session(convert(m, X)), X)
        rows.append({"timestamp_feature": label,
                     "max_abs_prob_diff": float(f"{np.abs(p_sk - p_ox).max():.2e}"),
                     "rows_with_diff_over_0.01": int((np.abs(p_sk - p_ox) > 0.01).sum()),
                     "decisions_flipped_at_0.5": int(((p_sk >= .5) != (p_ox >= .5)).sum())})
    return pd.DataFrame(rows)
