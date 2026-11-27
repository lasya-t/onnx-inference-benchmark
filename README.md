# onnx-inference-benchmark

Is it worth converting a scikit-learn model to ONNX for serving? I benchmarked three models (a scaled
logistic regression pipeline, a 200-tree random forest and a 200-tree gradient boosting model) on
the same data, with scikit-learn's `predict_proba` against onnxruntime. I measured latency, throughput, size
and whether the two give the same answers.

The data is `make_classification`: 40,000 rows, 30 features on very different scales, 10% positives.
Numbers below come from one run on a 2-core cloud VM. Timings move by ±20% between runs; the
ratios are what matter.

## Results

`python -m onnxbench` (with `PYTHONPATH=src`, about two minutes).

### One request at a time

| model | sklearn p50 | sklearn p99 | onnx p50 | onnx p99 | speedup at p50 |
|---|---|---|---|---|---|
| logistic regression | 221 µs | 290 µs | 6 µs | 13 µs | 37× |
| gradient boosting | 234 µs | 447 µs | 12 µs | 27 µs | 20× |
| random forest | 9.8 ms | 16.3 ms | 36 µs | 80 µs | 269× |
| random forest, `n_jobs=-1` | 33.3 ms | 44.8 ms | 39 µs | 88 µs | 845× |

This is where ONNX pays off. scikit-learn spends most of a single-row call on Python overhead: input
validation and, for the forest, a loop over 200 trees. **Leaving `n_jobs=-1` on a forest you serve
makes it 3× slower per request**, because each row is fanned out to worker threads.

### Batches

| model | batch | sklearn rows/s | onnx rows/s | speedup |
|---|---|---|---|---|
| logistic regression | 100 | 344k | 4.3M | 12.4× |
| logistic regression | 10,000 | 6.7M | 7.1M | 1.1× |
| random forest | 100 | 7.1k | 56k | 7.9× |
| random forest | 10,000 | 65k | 60k | 0.9× |
| gradient boosting | 100 | 175k | 232k | 1.3× |
| gradient boosting | 10,000 | 384k | 235k | **0.6×** |

**For big batches the advantage disappears**, and for gradient boosting ONNX is slower, at least on one
thread. Once the per-call overhead is spread over 10,000 rows, scikit-learn's compiled code is as fast or
faster. For nightly batch scoring there is little to gain.

### Threads (batch of 10,000)

| model | onnx 1 thread | onnx 2 threads |
|---|---|---|
| logistic regression | 7.1M rows/s | 8.7M |
| random forest | 61k | 118k |
| gradient boosting | 227k | 397k |

With both cores onnxruntime overtakes scikit-learn on every model: 1.2× on the forest, even when
scikit-learn also uses both cores, and 1.1× on gradient boosting. All the other tables use one thread on each
side, so the comparison is fair.

### Do they agree?

| model | max probability difference | decisions flipped at 0.5 | AUC sklearn | AUC onnx |
|---|---|---|---|---|
| logistic regression | 1.9e-7 | 0 | 0.7078 | 0.7078 |
| random forest | 7.7e-7 | 0 | 0.9425 | 0.9425 |
| gradient boosting | 7.4e-7 | 0 | 0.9364 | 0.9364 |

ONNX runs in float32, so small differences are expected. None changed a decision on the 10,000 test rows.

**Unix timestamps.** float32 has about 7 significant digits, and near 1.7e9 it can only step in
128-second increments, so I expected tree splits on a raw epoch-seconds feature to break after conversion.
They didn't: no differences and no flipped decisions. scikit-learn trees *also* cast inputs to float32 before
splitting (a split between `1.7e9+1` and `1.7e9+100` lands on `1700000064.0`). The two agree because they
are equally blind. The lesson is about the feature, not ONNX: subtract an offset from timestamps before
a tree model sees them.

### Size

| model | pickle | onnx |
|---|---|---|
| logistic regression | 2 KB | 1 KB |
| random forest | 16.5 MB | 8.1 MB |
| gradient boosting | 257 KB | 104 KB |

### A conversion that failed

`HistGradientBoostingClassifier` didn't convert with skl2onnx 1.20 and scikit-learn 1.9; the converter
put a boolean where ONNX expects an integer. The command prints whether it converts on your versions. I
used the classic `GradientBoostingClassifier` instead. Check that the conversion works for your exact
versions before planning to serve a model this way.

## Notes

- Probabilities come out as a plain tensor (`zipmap=False`). The default output is a list of dicts, one per
  row, which is slower to read and awkward to use.
- The input is declared float32; the session casts the rows before each call.

## Layout

```
src/onnxbench/models.py   data, models, conversion, sessions
src/onnxbench/bench.py    latency, throughput, agreement, size, timestamp check
tests/                    pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m onnxbench
pytest -q
```
