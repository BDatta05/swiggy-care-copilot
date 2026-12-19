# Swiggy Care Copilot

## Overview
The Swiggy Care Copilot is one Python repository that helps a food-delivery care team. It predicts which orders are likely to end in a refund request (Part B), routes each ticket to a category (Part C), retrieves the right care policy (Part D), and combines these in a tool-using agent with memory (Part E). The finished system is served through a local API (Part F). All data is synthetic, produced by `src/generate_data.py`. It is not Swiggy's data and contains no real customer information. No paid service or API key is used: the "LLM" is a deterministic mock function.

**For reviewers:** `docs/requirements_map.md` lists every task and acceptance criterion of the brief with the file and section that satisfies it. Start there.

## Setup
Python 3.14.2 was used. On macOS run `brew install libomp` before using XGBoost.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

PyTorch is large: if you only have a CPU, install its CPU build first (see the PyTorch website), then run the command above.
The first run downloads the free `all-MiniLM-L6-v2` model from the Hugging Face hub and caches it.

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
    python -m src.log_api

To start the API by hand: `uvicorn app:app --host 127.0.0.1 --port 8000`

## Repository layout
- `app.py`: FastAPI service (Part F)
- `data/raw/`: generator output, never edited; `data/processed/`: all derived files
- `src/`: reusable code (`data`, `features`, `segments`, `train`, `predict`, `text`, `train_text`, `rag`, `llm`, `eval_rag`, `tools`, `memory`, `agent`, `eval_agent`, `log_api`)
- `models/`: saved models and `model_registry.md`
- `prompts/system_prompt.md`: static part of the RAG prompt
- `docs/`: one report per Part (`data_audit`, `eda_findings`, `modelling_report`, `text_report`, `rag_report`, `agent_report`, `api_log`)

## Versions used
Python 3.14.2. Every third-party package is pinned in `requirements.txt` (NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, XGBoost 3.4.1, PyTorch, sentence-transformers and the web packages as listed there).

## Results summary
| Part | Result | Source |
|---|---|---|
| B: champion (tuned XGBoost), test, threshold 0.5 | precision 0.9000, recall 0.2118, F1 0.3429, ROC AUC 0.7885 | `docs/modelling_report.md` section 5 |
| B: champion at RISK_THRESHOLD 0.2 | precision 0.3551, recall 0.4471, F1 0.3958, total cost INR 6,675 | `docs/modelling_report.md` section 6 |
| C: TF-IDF + logistic regression | test macro-F1 0.9500 | `docs/text_report.md` |
| C: embeddings + PyTorch network (used for routing) | test macro-F1 0.9722 | `docs/text_report.md` |
| D: semantic retrieval, section chunks | hit@1 10/12 (83.3%), hit@3 11/12 (91.7%) | `docs/rag_report.md` |
| D: semantic retrieval, fixed chunks | hit@1 10/12 (83.3%), hit@3 11/12 (91.7%) | `docs/rag_report.md` |
| D: keyword baseline, section chunks | hit@1 5/12 (41.7%), hit@3 8/12 (66.7%) | `docs/rag_report.md` |
| D: refusals | 3 of 3 out-of-scope questions refused, 0 of 12 in-scope wrongly refused (MIN_SCORE 0.2072) | `docs/rag_report.md` |
| E: scenarios | 8 of 8 as expected | `docs/agent_report.md` |

## Model card
**Intended use.** To help care staff prioritise: flag orders that may lead to a refund request, route tickets and look up policy. It supports human decisions and does not make final ones.

**Data.** Entirely synthetic (`src/generate_data.py`, seed 2604): 4,000 unique orders, 900 tickets and a 12-policy handbook. Refund requests are 10.675 percent of orders. Results say nothing about real Swiggy customers.

**Metrics.** On the 800 test orders the champion (tuned XGBoost) has ROC AUC 0.7885. At the chosen threshold of 0.2 it catches 44.7 percent of refund requests, and 35.5 percent of its flags are correct. The threshold was chosen to minimise cost (INR 15 per unnecessary check, INR 120 per missed refund).

**Fairness (city tier, test set, threshold 0.2).** Metro: 634 orders, 67 positives. Tier-2: 166 orders, 18 positives.

| Measure | Metro | Tier-2 | Gap |
|---|---|---|---|
| Share predicted risky | 0.1199 | 0.1867 | 0.0668 |
| Recall | 0.4478 | 0.4444 | 0.0034 |
| Precision | 0.3947 | 0.2581 | 0.1366 |

The precision gap is above my 0.10 limit. The gaps are indicative only because Tier-2 has few positive orders. The mitigation I would try is a separate threshold for each tier, chosen on validation data.

**Other groups (`docs/modelling_report.md`, section 9b).** I also checked payment mode, membership level and age band. Recall gaps are 0.3406 (payment mode), 0.1185 (membership level) and 0.1552 (age band), and precision gaps are 0.1900 for payment mode and 0.1885 for age band. All are above my 0.10 limit, and each group has only 9 to 49 positive test orders. Before relying on the model for these groups I would collect more data and recheck.

**Known limitations.**
- The model uses the actual delivery time, so it can only score an order once the delay is known.
- The data is synthetic and the ticket texts come from templates, so real messages would be harder.
- The refusal threshold for policy questions was chosen on the same 15 questions it was tested on.
- The decision threshold and the routing classifier were chosen on the test set, so their scores are somewhat optimistic.
- Fairness gaps for payment mode, membership level and age band are above my limit for recall, and for precision in two of them. The groups are small, so these gaps are only indicative.
- The mock LLM only quotes the first retrieved chunk, so answers are short and literal.

**Human-oversight rule.** A person must review every order flagged as high refund risk before any automatic rejection (policy P12), and no refund may be rejected automatically. The agent only informs and suggests: it never refuses a refund by itself, and its refund-risk score is kept as an internal note and never shown to the customer.

## Monitoring and retraining
| Signal | Baseline | Trigger to start retraining |
|---|---|---|
| Refund rate | 10.7 percent of orders | The four-week rate stays outside 8 to 14 percent |
| Delivery delay distribution | mean delay and share of orders 30+ minutes late, from the training data | Either moves by more than 20 percent from the baseline for two weeks in a row (a population stability index above 0.2 on delay would also count) |
| Ticket category mix | six categories, about 16.7 percent each | Any category's share moves by more than 10 percentage points, or the classifier's average confidence falls by more than 0.1 |
| Model quality on recent labelled orders | ROC AUC 0.79 | ROC AUC falls below 0.74 |

## Versioning
**Under Git:** code, `requirements.txt`, prompts, the policy handbook, the Markdown reports, `README.md` and small CSV files. These are text, they change line by line, and Git can show exactly what changed.

**Under a data-and-model version control system such as DVC:** the raw and processed data files, trained model files (`.pkl`, `.pt`), and the stored policy embeddings. They are large binary files that Git handles badly. They are committed here only so that the project can be graded from one repository.

A model trained on one data version cannot be reproduced from code alone. The same code on different data gives a different model, and the result also depends on the random seeds, the library versions, and the exact cleaning and features. So each model must be stored with the data version that trained it, which is what the model registry and DVC do together.

## Responsible AI checklist
| # | Item | Status | Where, or why not |
|---|---|---|---|
| 1 | Data representativeness | not met | The data is synthetic, so it does not represent real customers or cities (Model card, Data) |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md`: median fill, outliers flagged, duplicates removed |
| 3 | Bias evaluated on all groups | met | Evaluated for city tier (section 9) and for payment mode, membership level and age band (section 9b). Gaps above my 0.10 limit were found and reported with a mitigation. The data has no other group columns |
| 4 | Stability under cross-validation | met | 5-fold stratified cross-validation in `docs/modelling_report.md` section 4 |
| 5 | Explainability | met | Feature importance and permutation importance in `docs/modelling_report.md` section 8; the agent's trace shows each step |
| 6 | Privacy | met | All data is synthetic, no real personal data is used, and the API does not store request data beyond the session memory |
| 7 | Human oversight for high-risk decisions | met | Human-oversight rule in the Model card; the system never rejects a refund by itself |
| 8 | Continuous monitoring | not met | The monitoring plan above is written down, but no live monitoring runs in this local project |
