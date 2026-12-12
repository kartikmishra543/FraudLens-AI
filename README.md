# FraudLens AI
### Payment fraud probability, calibration and cost-aware decisions

Educational project prototype for Probability for Artificial Intelligence (PAI). No actual transactions or customer data are used.

## Research question
Can we improve the reliability of fraud probabilities and make more sensible payment decisions by using calibrated probabilities and expected financial costs, instead of relying on a fixed classifier threshold?

## Start here
Open `index.html` in a modern browser. It works offline and requires no installations. The browser uses exported coefficients from the trained Python model, not a random risk score. The three scenario buttons let you explore routine, uncertain and high-risk transactions. Change the cost assumptions and observe how the suggested action changes. The Bayes calculator is a separate educational example.

## Python version (Windows PowerShell)
Extract this ZIP, open the folder in VS Code, and run in its terminal:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The pre-trained model export is included. To regenerate the synthetic dataset and models, then rebuild the standalone browser version:

```powershell
.\.venv\Scripts\python.exe model.py
.\.venv\Scripts\python.exe build_demo.py
```

For macOS/Linux substitute `python3` for `py` and `.venv/bin/python` for the virtual environment interpreter. To test, install `pytest` and run `python -m pytest -q` inside the activated environment.

## Experimental design
- 18,000 synthetic transactions; random seed 42. Fraud labels are Bernoulli samples from an explicitly defined nonlinear probability function, not real observed fraud.
- Features: log transaction amount, recent payment count, new device, location mismatch, failed attempts and late-night indicator. No protected demographic attributes.
- Stratified 60/20/20 train/calibration/test split (10,800 / 3,600 / 3,600). Standardization is learned only on training data.
- A class-weighted logistic regression intentionally illustrates why raw classification scores can be misleading as probabilities when classes are imbalanced. Weighted regularized negative log likelihood is optimized.
- A separate logistic sigmoid calibrator (Platt-style) maps raw logits to probabilities using only the calibration split.
- A small neural network (16 and 8 hidden units) provides a comparison. Its raw probabilities are not separately calibrated.
- The final test set is excluded from model fitting and calibration. Results are for one synthetic distribution and split, not proof of real-world accuracy.

## Probability concepts
1. Bernoulli random variable: fraud is either 0 or 1.
2. Conditional probability: p = P(fraud | transaction features).
3. Logistic regression: p = sigmoid(b + sum(w_i x_i)); the raw class-weighted score is then calibrated.
4. Calibration: predicted probabilities should agree with observed frequencies. The calibration plot shows ten equal-width bins and 95% Wilson intervals; a sparse bin may have a wide interval. The browser uses hollow markers for bins with fewer than 20 examples.
5. Bayes' theorem: P(F | A) = P(A | F) P(F) / [P(A | F)P(F) + P(A | not F)P(not F)]. A standalone calculator makes base rates visible.
6. Expected value and decision-making: under the default hypothetical loss assumptions, with amount A and calibrated fraud chance p:
   - Approve: p × A (entire amount lost on fraud).
   - Review: ₹100 + 0.10 × p × A (assumes review catches 90% of fraud and causes no other losses).
   - Block: (1 − p) × (₹50 + 0.02 × A) (assumes fraud is fully prevented, but false blocks have a cost).
   - Select the action with the smallest expected cost. These are adjustable educational assumptions, not validated cost estimates. The approval loss is not the expected cost of the chosen decision.

## Results on the held-out test set
| Model | ROC-AUC | Average precision | Brier score | Log loss |
|---|---:|---:|---:|---:|
| Raw weighted logistic | 0.7961 | 0.2636 | 0.1825 | 0.5482 |
| Calibrated logistic | 0.7961 | 0.2636 | 0.0458 | 0.1766 |
| Neural network | 0.7895 | 0.2509 | 0.0464 | 0.1789 |

Calibration improves probability reliability relative to the weighted raw baseline without changing its ranking (AUC). Lower Brier and log loss are better, higher AUC and AP are better. Fraud prevalence is approximately 5.46%; accuracy alone would be misleading. The neural network and calibrated logistic model performed similarly on this synthetic distribution. The calibrated logistic is selected for its interpretability and calibration performance; no claim of universal superiority is made.

## Limitations and next steps
Synthetic labels are generated from a known probability model, and the model is evaluated on the same synthetic distribution. There is no real fraud validation, real cost study, external validation, concept drift assessment, or fairness audit. Feature contributions are associations in a model, not causal explanations. Do not use the project for real approval, review or blocking. Potential extensions: use a licensed public fraud dataset, temporal splits, measure subgroup calibration where appropriate, compare unweighted logistic regression and isotonic calibration, and evaluate uncertainty and actual review costs.

## Files
- `index.html`: self-contained offline interactive dashboard.
- `app.py`: Streamlit interface.
- `model.py`: synthetic generation, training, evaluation, inference and decision policy.
- `model_data.json`: exported trained coefficients and evaluation results.
- `synthetic_transactions.csv`: generated data with labels.
- `dashboard_template.html`, `build_demo.py`: browser source and build script.
- `test_model.py`: model unit tests.
- `requirements.txt`: Python dependencies.

## Before course submission
Confirm the course's actual submission format and AI-assistance rules. This is an AI-assisted starter implementation: read the source, run the experiments yourself, personalize the project, write your own reflection, and disclose AI assistance as required. The official public PAI page describes a final project of the learner's own design (https://pai.stanford.edu/); the private project rubric has not been verified.

Suggested reflection prompts: Why does calibration matter even if ranking does not change? Why is the base rate important? What happens if manual reviews become expensive? Why might this synthetic model fail in production?
