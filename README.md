# CellScope | How do model choices change classification errors?

Independent student portfolio project by Lakshya Chauhan, developed with AI assistance after studying neural networks and AI workflows through NVIDIA training. No NVIDIA affiliation or endorsement.

Open **index.html** in a browser. Try thresholds 0.25, 0.50 and 0.75. Watch what happens to missed positives as the threshold rises.

## Experiment

[Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B), W. Wolberg, W. Street and O. Mangasarian, UCI, CC BY 4.0. Loaded with scikit-learn. The inputs are 30 numerical features derived from cell nuclei in digitized fine needle aspirate images. No raw images or patient input. Malignant is encoded as positive.

Both algorithms use identical stratified five-fold splits with seed 42. Standardization is fitted inside each training fold. Every sample receives one out-of-fold score. The neural network has two hidden layers with 16 and 8 units. Metrics pool all held-out scores.

|Model at threshold 0.50|ROC AUC|Missed positives|False positives|
|---|---:|---:|---:|
|Logistic regression|0.9947|12|3|
|Neural network|0.9923|11|8|

The neural network missed one fewer positive but flagged five more benign samples. Logistic regression made fewer total errors. One split strategy and a small dataset cannot establish a general winner. Exploring thresholds here is descriptive. Use independent validation data before choosing a threshold and an untouched test set for final evaluation. No external or clinical validation. Educational use only.

## Reproduce on Windows with Python 3.11

Run in PowerShell from the extracted project folder.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe evaluate.py

This rebuilds index.html from template.html on CPU. No CUDA required. Numerical results may vary slightly by environment. Optional Node.js test with node test.cjs checks that raising the threshold never reduces missed cases across 99 settings.

## Portfolio exercise

Record the paired error counts at 0.25 and 0.75. Explain why sensitivity changes while ROC AUC stays fixed. Include your observation in your GitHub README before sharing.
