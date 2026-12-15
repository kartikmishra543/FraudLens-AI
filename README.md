# FraudLens AI

**AI-powered payment fraud risk detector | Probability, machine learning and risk-based decisions**

FraudLens AI is my final project for Stanford's Probability for AI (PAI) course, completed in 2026.

Working in fintech made me curious about how payment systems can make better decisions when the risk of fraud is uncertain. Instead of simply predicting whether a payment is fraudulent, this project explores how reliable that prediction is and how much a wrong decision could cost.

[View my Stanford PAI certificate and verified final project badge](https://pai.stanford.edu/pai1/certificate/4rcvkl)

## What the application does

- Estimates fraud probability using transaction amount, payment frequency, device information, location mismatch, failed attempts and time of day.
- Compares raw predictions with calibrated probabilities.
- Shows how individual features contribute to the model's prediction.
- Calculates the expected cost of approving, reviewing or blocking a payment.
- Lets users explore different transaction scenarios and adjust financial assumptions.
- Includes calibration charts and an interactive Bayes' theorem example.

## Key results

The models were evaluated on 3,600 held-out simulated transactions.

| Model | ROC-AUC ↑ | Average precision ↑ | Brier score ↓ | Log loss ↓ | Average calibration gap ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw weighted logistic regression | 0.7961 | 0.2636 | 0.1825 | 0.5482 | 32.99 pp |
| Calibrated logistic regression | 0.7961 | 0.2636 | 0.0458 | 0.1766 | 0.57 pp |
| Neural network | 0.7895 | 0.2509 | 0.0464 | 0.1789 | 0.42 pp |

**The main finding:** calibration reduced the Brier score by approximately 74.9% and the average calibration gap by 98.3% compared with the class-weighted logistic regression baseline, without changing its ROC-AUC.

The average calibration gap is the sample-weighted absolute difference between predicted and observed fraud frequencies across ten probability bins. Values are shown in percentage points (pp). Lower Brier score, log loss and calibration gap are better; higher ROC-AUC and average precision are better.

The neural network achieved a slightly smaller calibration gap, while calibrated logistic regression had a slightly better Brier score and ROC-AUC. I use the latter in the interactive simulator because its predictions are easier to explain. These results apply only to this simulated experiment.

## How it works

```mermaid
flowchart TD
    A[Transaction features] --> B[Feature preprocessing]
    B --> C[Weighted logistic regression]
    C --> D[Probability calibration]
    D --> E[Expected cost comparison]
    E --> F[Approve]
    E --> G[Manual review]
    E --> H[Block]
```

A class-weighted logistic regression produces the initial fraud score. A separate sigmoid calibrator (Platt-style calibration) converts its logits into estimated probabilities. The decision layer compares expected costs and recommends the action with the lowest cost under the selected assumptions.

For example, if a ₹10,000 payment has a calibrated fraud probability of 10%, the expected loss from approving it is ₹1,000, assuming the full amount is lost when fraud occurs. The dashboard also accounts for hypothetical review costs, missed fraud and false blocks.

## Dataset and methodology

The experiment uses **18,000 synthetic payment transactions**, including 982 fraud cases (approximately 5.46%). Fraud labels are sampled from a defined nonlinear probability function; they are not real customer outcomes.

| Split | Transactions | Purpose |
| --- | ---: | --- |
| Training (60%) | 10,800 | Fit preprocessing and prediction models |
| Calibration (20%) | 3,600 | Fit the probability calibrator |
| Test (20%) | 3,600 | Evaluate predictions |

The split is stratified with random seed 42. Standardization is fitted on training data only. The comparison neural network has two hidden layers with 16 and 8 units. The test data was excluded from model fitting and calibration, although its results were inspected during project development.

Class weighting intentionally provides an example of how a useful classification score can differ from a reliable probability. Calibration charts include 95% Wilson intervals to show uncertainty in observed fraud frequencies.

## Try the project

### Browser version

Download or clone the repository and open [`index.html`](index.html) in a browser. No installation, API key or internet connection is required. The dashboard uses exported parameters from the trained logistic model.

Try the routine, uncertain and high-risk transaction presets, then change the inputs and see how the recommended decision changes.

### Streamlit version

```bash
git clone https://github.com/kartikmishra543/FraudLens-AI.git
cd FraudLens-AI
```

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

The model export is included, so retraining is optional. To regenerate the dataset, retrain the models, rebuild the browser demo and run the tests, use the virtual environment's Python interpreter with these commands:

```bash
python model.py
python build_demo.py
python -m pip install pytest
python -m pytest -q
```

## Tech stack

Python · NumPy · Pandas · scikit-learn · Streamlit · Plotly · HTML · CSS · JavaScript

## Project structure

| File | Purpose |
| --- | --- |
| `index.html` | Standalone interactive browser demo |
| `app.py` | Streamlit application |
| `model.py` | Data generation, training, evaluation and risk decisions |
| `model_data.json` | Exported model parameters and evaluation results |
| `synthetic_transactions.csv` | Simulated payment dataset |
| `dashboard_template.html` | Browser dashboard template |
| `build_demo.py` | Script to rebuild the browser demo |
| `test_model.py` | Unit tests |
| `requirements.txt` | Python dependencies |

## What I explored through PAI

This project brings together conditional probability, Bayes' theorem, Bernoulli random variables, maximum likelihood, logistic regression, neural networks, probability calibration and expected value.

The key takeaway is that a good classifier is not necessarily a reliable probability estimator. In payments, the confidence behind a prediction and the consequences of acting on it both matter.

## Limitations and future work

This is an educational prototype, not a production fraud detection system. The data and decision costs are simulated. The model has not been validated against real-world fraud, changing transaction patterns or subgroup fairness outcomes. Feature contributions describe model associations, not causal effects.

Future improvements could include evaluating on a licensed real-world dataset, comparing unweighted logistic regression and alternative calibration methods, using time-based validation and testing realistic review costs.

## Acknowledgements and AI assistance

I chose the project topic based on my fintech experience and guided the practical use case. ChatGPT assisted with implementation, synthetic data generation, model training, testing and documentation.

Thank you to Chris Piech, Kelly Cochran, my section leader Moiz Ali Talpur and the Stanford PAI community for the learning experience.

**Kartik Mishra** | Software Engineer | AI Engineering & Fintech
