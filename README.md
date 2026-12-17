# Swiggy Care Copilot

## Overview
Refund-risk prediction, ticket triage and policy-grounded answers for a food-delivery care team. All data is synthetic.

## Setup
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## How to reproduce
Run from the repository root, in this order:

    python src/generate_data.py
    python -m src.data
    python -m src.features

## Repository layout
- `data/raw/`: generator output, never edited
- `data/processed/`: derived files
- `src/`: reusable code
- `docs/`: reports

## Versions used
NumPy 2.5.5, pandas 3.1.1. Add your Python version from `python --version`.

