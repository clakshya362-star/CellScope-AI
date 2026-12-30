# CellScope AI
**Lakshya Chauhan · Independent student project inspired by NVIDIA coursework**

Does a laptop GPU shorten training for a small tabular classification task? On this machine, the CPU finished every measured fit faster than the GPU. The two devices produced identical aggregate neural network metrics.

![Individual fit times and classification errors](benchmark.png)

## Results from the reference run

| Model | Accuracy | Sensitivity | Specificity | ROC AUC | Missed positives | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 97.36% | 94.34% | 99.16% | 0.9947 | 12 | 3 |
| PyTorch CPU | 97.19% | 94.81% | 98.60% | 0.9908 | 11 | 5 |
| PyTorch CUDA | 97.19% | 94.81% | 98.60% | 0.9908 | 11 | 5 |

At 0.50 the neural network missed one fewer positive and raised two more false alarms. The accuracy difference amounts to one sample. These results do not establish a general winner.

## Reproduce

With Python 3.11 and the project's activated virtual environment, run from this directory. For the reference NVIDIA configuration on Windows, install the CUDA build first.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m streamlit run cellscope_gpu.py
```

Choose **Run CPU + GPU benchmark**. The app supports CPU-only environments too. Change the threshold to explore sensitivity and specificity. Save your own export separately to preserve the reference run.

Run `python report.py` to check the bundled JSON and rebuild the figure without training. It checks counts and derived metrics. ROC AUC comes from the export because individual predictions are unavailable there.

## Experiment design

- [UCI Wisconsin Diagnostic Breast Cancer](https://doi.org/10.24432/C5DW2B), Wolberg, Street and Mangasarian, CC BY 4.0, loaded through scikit-learn. Each of 569 rows contains 30 measurements derived from cell nuclei. Malignant is positive (212 cases), benign is negative (357).
- Five stratified folds, seed 42. Each scaler fits only training rows. Metrics pool held-out predictions from the final repeat of each fold.
- PyTorch 2.9.1+cu128, CUDA 12.8, four PyTorch CPU threads, GeForce GTX 1650 Ti Max-Q. Identical initial weights per fold across devices. ReLU network 30 → 32 → 16 → 1, binary cross-entropy with logits, Adam at 0.005, 100 full-batch updates.
- One warm-up and three measured fits per fold per device. CUDA synchronized around each timed loop. Median CPU 118.84 ms, GPU 261.02 ms. The 54.5% reduction uses GPU time as the denominator. Timings exclude data preparation, device transfer, model setup and prediction. Logistic regression is outside this timing comparison.
- GPU dispatch overhead may matter at this scale. The experiment did not isolate its cause. CPU ran first, power and thermal conditions were uncontrolled, and repeats share folds. Future work could vary batch size and alternate device order.
- Educational only. No clinical validation or external test cohort. Threshold exploration is descriptive.

Developed with AI assistance. This independent project is unaffiliated with NVIDIA.
