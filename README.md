# Swiggy Care Copilot

## Overview
Refund-risk prediction, ticket triage and policy-grounded answers for a food-delivery care team. All data is synthetic.

## Setup
    pip install -r requirements.txt

## How to reproduce
Run from the repository root, in this order:

    python src/generate_data.py
    python -m src.data
    python -m src.features
    python -m src.segments
    python -m src.train
    python -m src.train_text
    python -m src.eval_rag
    python -m src.eval_agent

## Repository layout
- `data/raw/`: generator output, never edited
- `data/processed/`: derived files
- `src/`: reusable code
- `docs/`: reports

## Versions used
Python 3.14.2, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0
