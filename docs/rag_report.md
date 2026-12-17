# Retrieval (RAG) report

## 1. Chunking

Section chunker: 12 chunks. Fixed-size chunker (200 characters): 15 chunks.

Three fixed-size chunks that cut a word in half:

- `F001`: "more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. ## P02 - Refund Timelines Approved refunds go back to the original paym"

- `F002`: "ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"

- `F003`: "aced. ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery"

A cut separates a condition from its result, such as a delay limit from the credit amount. The half chunk can then be incomplete or misleading, and may mix two different policies.

## 2. Embeddings and similarity

Both matrices have 384 columns. Over 20 vector pairs, the largest difference between cosine_sim and scikit-learn was 4.44e-16. The section store is in data/processed/policy_store.json.

## 3. Retrieval evaluation

| method | hit@1 | hit@3 |
|---|---|---|
| semantic, section | 12/12 (100.0%) | 12/12 (100.0%) |
| semantic, fixed | 11/12 (91.7%) | 11/12 (91.7%) |
| keyword, section | 5/12 (41.7%) | 8/12 (66.7%) |
| keyword, fixed | 5/12 (41.7%) | 9/12 (75.0%) |

Top-1 result of each method:

| # | correct | semantic, section | semantic, fixed | keyword, section | keyword, fixed |
|---|---|---|---|---|---|
| 1 | P01 | P01 (hit) | F000 (hit) | P04 (miss) | F004 (miss) |
| 2 | P02 | P02 (hit) | F002 (hit) | P05 (miss) | F005 (miss) |
| 3 | P03 | P03 (hit) | F003 (hit) | P01 (miss) | F000 (miss) |
| 4 | P04 | P04 (hit) | F004 (hit) | P04 (hit) | F004 (hit) |
| 5 | P05 | P05 (hit) | F005 (hit) | P02 (miss) | F002 (miss) |
| 6 | P06 | P06 (hit) | F007 (hit) | P01 (miss) | F007 (hit) |
| 7 | P07 | P07 (hit) | F008 (hit) | P07 (hit) | F008 (hit) |
| 8 | P08 | P08 (hit) | F009 (hit) | P01 (miss) | F000 (miss) |
| 9 | P09 | P09 (hit) | F010 (hit) | P09 (hit) | F010 (hit) |
| 10 | P10 | P10 (hit) | F012 (hit) | P10 (hit) | F011 (hit) |
| 11 | P11 | P11 (hit) | F007 (miss) | P11 (hit) | F007 (miss) |
| 12 | P12 | P12 (hit) | F014 (hit) | P02 (miss) | F002 (miss) |

- Q1: keyword failed, semantic succeeded. Vocabulary gap: 'reached after an hour, the wait' vs '60 minutes after the promised ETA'.
- Q2: keyword failed, semantic succeeded. Vocabulary gap: 'money back in my bank' vs 'refunds to the original payment method'.
- Q3: keyword failed, semantic succeeded. Vocabulary gap: 'forgot to include my raita' vs 'missing item'.
- Q5: keyword failed, semantic succeeded. Vocabulary gap: 'debited, did not go through' vs 'deducted, not confirmed'.
- Q6: keyword failed, semantic succeeded. Vocabulary gap: 'cash, 3000 rupee' vs 'Cash on Delivery, up to 2000 INR'.
- Q8: keyword failed, semantic succeeded. Vocabulary gap: 'two coupons together' vs 'one promo code'.
- Q11: semantic (fixed) returned F007. Likely reason: fixed-size cuts split the policy, so no single piece carries its full meaning.
- Q12: keyword failed, semantic succeeded. Vocabulary gap: 'nobody solved, three days' vs 'unresolved for 48 hours, escalated'.

## 4. Initial retrieval and threshold-based refusal check

| question | expected | top-1 | score | answer |
|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | P01 | 0.653 | When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.6935 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| They forgot to include my raita | P03 | P03 | 0.7178 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| Amount debited from my UPI but the order did not go through | P05 | P05 | 0.519 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| Can I use two coupons together? | P08 | P08 | 0.4246 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| The app freezes whenever I open the cart | P10 | P10 | 0.5306 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| Nobody solved my issue for three days, who do I talk to? | P12 | P12 | 0.6143 | A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection. [P12] |
| What is the capital of Australia? | none | P11 | 0.0207 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees | none | P10 | 0.1381 | No policy found for this question. |
| How do I invest in mutual funds? | none | P02 | 0.0462 | No policy found for this question. |

MIN_SCORE = 0.2072. Evidence: the highest top-1 score of an out-of-scope question was 0.1381, and the lowest in-scope score above it was 0.2763, so I took the midpoint. 12 of 12 in-scope answers cite the correct policy, 0 of 12 are wrongly refused, and 3 of 3 out-of-scope questions are refused. Limitation: the threshold was chosen on these same 15 questions.

## 5. RAG versus fine-tuning
The care handbook changes often, for example the 30-minute and 60-minute delay limits.
With retrieval, I edit the handbook and rebuild the store in seconds.
A fine-tuned model would need new training data and retraining after each change.
It could also keep repeating an old limit, or mix old and new rules.
Retrieval shows which policy an answer came from, so a care agent can check it.
It can also refuse when no policy is close enough to the question.
A trained model is better for predicting refund risk (Part B).
That task learns patterns across delay, rating and order history, which no policy text contains.

## 6. Query expansion and policy-scope improvements

The initial retrieval tests revealed ambiguity between several policy categories, particularly:
- Approved refunds (P02) and failed-payment reversals (P05).
- Missing items (P03) and food-quality complaints (P04).
- Order cancellation (P07) and payment failures (P05).
- Delivery compensation (P01) and food-quality complaints (P04).
- Unresolved support tickets (P12) and other customer complaints.

The query-expansion function in `src/rag.py` was extended with policy vocabulary for these customer paraphrases. It also handles additional descriptions of missing items, delivery delays, cancellation intent and unresolved support cases.

A policy-specific scope checker was added for the twelve handbook categories. It uses combinations of topic and intent rather than accepting any question containing a broad word such as food, payment or mobile. The `answer()` function in `src/llm.py` checks this scope before semantic retrieval and refuses questions that do not pass the scope check. It also refuses when the highest retrieval score is below the configured threshold.

The configured `MIN_SCORE` remains 0.2072. No threshold change was made during these improvements.

## 7. End-to-end regression evaluation

The following results were obtained after the retrieval, scope and answer-generation changes:

| Test | Result |
|---|---:|
| Original and paraphrased policy questions with correct citations | 24/24 (100%) |
| Unrelated and near-domain questions correctly refused | 15/15 (100%) |
| Near-domain refusal diagnostic subset | 7/7 (100%) |
| Combined automated test methods, including Part C | 12/12 passed |

The 24 policy questions contain two curated phrasings for each of the twelve policies. Each answer was checked against its expected policy ID. The unrelated-question set includes general knowledge, shopping, finance, programming, weather, nutrition and other non-care questions.

Automated regression tests are stored in `tests/test_rag.py`. The existing text-processing tests remain in `tests/test_text.py`.

These are curated development and regression tests. They are not an independent random sample of real customer tickets and should not be interpreted as evidence of 100% real-world accuracy.

## 8. Implementation limitations and evaluation safeguards

1. **Threshold selection:** The threshold of 0.2072 was selected using the same original 15 questions used in the initial threshold evaluation. That evaluation is exploratory, not an independent validation of refusal performance.

2. **Rule-based scope detection:** Policy recognition and query expansion use manually specified phrases and combinations of terms. Unseen wording may still cause false refusals or incorrect acceptance. A larger independently labelled dataset is needed to evaluate generalisation.

3. **Deterministic mock LLM:** The current `mock_llm()` is not a live generative language model. It extracts text from the first retrieved context chunk, keeps up to 75 words, and appends the source tag. It provides reproducible policy-grounded responses but does not perform open-ended language generation or combine evidence from several chunks.

4. **Similarity scores:** Cosine similarity scores and the configured threshold are retrieval measures, not calibrated probabilities of answer correctness.

5. **Policy source:** The care handbook is the project's demonstration dataset. Its contents should not be presented as verified current official Swiggy policies without independent confirmation.

6. **Further evaluation:** A larger, independently prepared set of in-scope and out-of-scope questions, including ambiguous and multi-intent complaints, is needed before making production-readiness claims.
