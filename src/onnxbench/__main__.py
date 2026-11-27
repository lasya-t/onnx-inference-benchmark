"""python -m onnxbench   (trains three models, a couple of minutes on two cores)"""
import warnings

import numpy as np
import pandas as pd

from onnxbench.bench import agreement, batch, epoch_seconds_check, single_row, sizes
from onnxbench.models import build, convert, data, hist_gbm, session

warnings.simplefilter("ignore")
pd.set_option("display.width", 200)


def main() -> None:
    Xtr, Xte, ytr, yte = data()
    lat, thr, agr, siz, threads = [], [], [], [], []
    for name, model in build().items():
        model.fit(Xtr, ytr)
        onx = convert(model, Xtr)
        sess = session(onx)
        if name == "random_forest":
            # trained on both cores; joblib then fans out every single-row call too
            lat.append({"model": "random_forest, n_jobs=-1", **single_row(model, sess, Xte, reps=300)})
            model.set_params(n_jobs=1)  # every other number compares one core against one thread
        lat.append({"model": name, **single_row(model, sess, Xte)})
        for n in (100, 10_000):
            thr.append({"model": name, **batch(model, sess, Xte, n)})
        agr.append({"model": name, **agreement(model, sess, Xte, yte)})
        siz.append({"model": name, **sizes(model, onx)})
        for t in (1, 2):
            threads.append({"model": name, "ort_threads": t, **batch(model, session(onx, t), Xte, 10_000)})
        if name == "random_forest":
            model.set_params(n_jobs=-1)
            threads.append({"model": name + ", sklearn n_jobs=-1", "ort_threads": 2,
                            **batch(model, session(onx, 2), Xte, 10_000)})
    for title, rows in (("single-row latency (microseconds)", lat), ("batch throughput", thr),
                        ("do they agree? (test set, 10,000 rows)", agr), ("size on disk", siz),
                        ("onnxruntime threads, batch of 10,000", threads)):
        print(f"\n== {title}\n{pd.DataFrame(rows).to_string(index=False)}")
    print("\n== float32 and Unix timestamps")
    print(epoch_seconds_check().to_string(index=False))
    try:
        convert(hist_gbm().fit(Xtr[:2000], ytr[:2000]), Xtr)
        print("\nHistGradientBoostingClassifier converted")
    except Exception as e:  # noqa: BLE001
        print(f"\nHistGradientBoostingClassifier did not convert: {type(e).__name__}: "
              f"{str(e).splitlines()[0][:90]}...")


if __name__ == "__main__":
    np.random.seed(0)
    main()
