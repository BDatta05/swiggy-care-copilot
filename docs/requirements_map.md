# Requirement map

This page lists each task of the project brief and where it is satisfied in this repository. Paths are relative to the repository root. Every number in the reports comes from running the code in `src/`; the commands are in the README under "How to reproduce".

## Part A: foundation, audit, cleaning, features
| Task | Where |
|---|---|
| Repository layout, pinned requirements, README with required headings | `requirements.txt`, `README.md` (Overview, Setup, How to reproduce, Repository layout, Versions used) |
| Generator saved unchanged, raw data committed and untouched | `src/generate_data.py`, `data/raw/` (rerunning the generator changes nothing) |
| At least 15 descriptive commits, each Part named | `git log` on `main` |
| `read_orders`, `read_tickets`, `audit_orders`, audit written as tables | `src/data.py`; `docs/data_audit.md` (raw shape, 80 duplicates, dtypes, missing counts, summary) |
| EDA items (a) to (d) | `docs/eda_findings.md`: (a) five-number summaries and skew, (b) 1.5 x IQR outliers, (c) correlations with refund_requested, (d) refund rates by city tier, payment mode, weather |
| `clean_orders` (duplicates, explicit date format, median fills, high-value flag) | `src/data.py`; choices explained in `docs/data_audit.md` under "Cleaning choices"; output `data/processed/orders_clean.csv` (4,000 rows) |
| `build_features` (date parts, delay features, distance band, ordinal membership, one-hot, ids kept) | `src/features.py`; band edges, ordinal reasoning and the no-scaling reason in `docs/data_audit.md` under "Feature choices"; output `data/processed/orders_features.csv` |

## Part B: segments and the refund-risk model
| Task | Where |
|---|---|
| K-Means for K = 2 to 6, choice of K, profiles, saved files | `src/segments.py`; `docs/modelling_report.md` section 1; `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl` |
| Stratified 80/20 split with class counts | `src/train.py`; `docs/modelling_report.md` section 2 |
| Always-no-refund accuracy, why accuracy misleads, logistic regression with confusion matrix | section 3 |
| Random forest and XGBoost, cross-validation table, overfitting comments | section 4 |
| Grid search, randomized search, scoring justification, champion by CV score | section 5 |
| Cost-based threshold table, cheapest threshold saved as `RISK_THRESHOLD` | section 6; `src/predict.py` |
| L1 versus L2, out-of-bag score, impurity and permutation importance | sections 7 and 8 |
| Fairness for Metro and Tier-2, plus other groups | section 9 (city tier) and section 9b (payment mode, membership level, age band) |
| Versioning, registry, `load_model`, `predict_one`, `predict_batch` | `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`, `src/predict.py` |

## Part C: ticket classification
| Task | Where |
|---|---|
| `clean_text`, `preprocess`, five before-and-after examples, three stemming-versus-lemma words | `src/text.py`; `docs/text_report.md` section 1 |
| Bag of Words and TF-IDF sizes, `tfidf_manual` worked example, top five terms | section 2 |
| Class balance | section 3 |
| TF-IDF + logistic regression, per-class metrics, 6 x 6 confusion matrix | section 4; `models/ticket_tfidf_v1.pkl` |
| Sentence embeddings + PyTorch network, loss table, metrics | section 5; `src/train_text.py`; `models/ticket_mlp_v1.pt` |
| Comparison, at least five errors with causes, chosen classifier, `classify_ticket` | section 6; `src/text.py`; `models/router.json` |

## Part D: policy retrieval (RAG)
| Task | Where |
|---|---|
| Section and fixed-size chunkers, three mid-word examples | `src/rag.py`; `docs/rag_report.md` section 1 |
| Embeddings, own `cosine_sim` checked against scikit-learn | section 2 |
| Stored vectors and `retrieve` | `data/processed/policy_store.json`; `src/rag.py` |
| Retrieval evaluation (hit@1, hit@3, keyword baseline, vocabulary gaps, failures explained) | section 3; `src/eval_rag.py` |
| Prompt builder, saved system prompt, mock LLM, `answer` | `src/llm.py`, `prompts/system_prompt.md` |
| Hallucination check, `MIN_SCORE` and its evidence | section 4; `data/processed/rag_config.json` |
| RAG versus fine-tuning | section 5 |

## Part E: agent with tools and memory
| Task | Where |
|---|---|
| Four tools with docstrings and error keys | `src/tools.py` |
| Agent loop (Perceive, Reason, Act, Observe), rule table, trace format | `src/agent.py`; `docs/agent_report.md` section 1 |
| Refusal of malformed ID, empty message and unknown ID | `docs/agent_report.md` section 2 |
| Memory (buffer, key facts, vector memory, 150-token guard) | `src/memory.py` |
| Scripted 12-turn session with transcript | section 3 (buffer size, dropped turns, recalled turns, and which memory component answered) |
| Eight scenarios against expected values | section 4 |
| Single agent or several | section 5 |

## Part F: serving, batch versus real time, model card
| Task | Where |
|---|---|
| Four endpoints, invalid input rejected, one Memory per session | `app.py` |
| Real requests and responses with timings, start command | `docs/api_log.md` sections 1 and 2 (three pairs per POST endpoint, one rejection each) |
| `predict_one` versus `predict_batch`, timing table, when to use each | `docs/api_log.md` section 3; `src/predict.py` |
| Results summary, model card, monitoring, versioning, Responsible AI checklist | `README.md` |
