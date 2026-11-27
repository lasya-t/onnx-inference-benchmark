import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from onnxbench.bench import agreement, batch, epoch_seconds_check, single_row
from onnxbench.models import build, convert, data, onnx_proba, session


@pytest.fixture(scope="module")
def split():
    Xtr, Xte, ytr, yte = data(n=4_000)
    return Xtr, Xte[:1000], ytr, yte[:1000]


@pytest.fixture(scope="module")
def logreg(split):
    Xtr, _, ytr, _ = split
    m = build()["logreg"].fit(Xtr, ytr)
    return m, session(convert(m, Xtr))


def test_pipeline_converts_and_agrees(split, logreg):
    _, Xte, _, yte = split
    a = agreement(*logreg, Xte, yte)
    assert a["max_abs_prob_diff"] < 1e-5 and a["decisions_flipped_at_0.5"] == 0


def test_forest_converts_and_agrees(split):
    Xtr, Xte, ytr, _ = split
    m = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=0).fit(Xtr, ytr)
    p = onnx_proba(session(convert(m, Xtr)), Xte)
    assert np.abs(p - m.predict_proba(Xte)[:, 1]).max() < 1e-5


def test_zipmap_off_gives_a_plain_tensor(split, logreg):
    _, Xte, _, _ = split
    sess = logreg[1]
    out = sess.run(None, {sess.get_inputs()[0].name: Xte[:5].astype(np.float32)})[1]
    assert isinstance(out, np.ndarray) and out.shape == (5, 2)


def test_benchmarks_report_numbers(split, logreg):
    _, Xte, _, _ = split
    r = single_row(*logreg, Xte, reps=50)
    assert r["onnx_p50_us"] > 0 and r["sklearn_p50_us"] > 0
    assert batch(*logreg, Xte, 500, reps=2)["onnx_rows_per_s"] > 0


def test_timestamps_survive_conversion():
    t = epoch_seconds_check(n=4_000)
    assert (t.decisions_flipped_at_0_5 if "decisions_flipped_at_0_5" in t else t["decisions_flipped_at_0.5"]).sum() == 0
