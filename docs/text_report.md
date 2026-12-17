# Text classification report

## 1. Cleaning examples

| original | cleaned |
|---|---|
| the wallet payment did not go through yet money is gone, also unable to update my delivery address in the application | the wallet payment did not go through yet money is gone also unable to update my delivery address in the application |
| the promo code field does not load and the screen goes blank, need a quick solution | the promo code field does not load and the screen goes blank need a quick solution |
| I have been waiting since 46 minutes beyond the promised time, please help | i have been waiting since minutes beyond the promised time please help |
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | cancelled my order last week and the money has not returned also they packed the wrong item and forgot the extra side this is urgent |
| food still has not reached me after waiting so long, kindly resolve | food still has not reached me after waiting so long kindly resolve |

I chose Porter stemming. Words where it differs from lemmatization (verb form):

| word | stem (chosen) | lemma |
|---|---|---|
| delivered | deliv | deliver |
| received | receiv | receive |
| charged | charg | charge |

Routing only needs different forms of a word to match each other, not to be readable words. Stemming does that, is fast, and needs no dictionary download when the system runs.

Negation handling: common negative words such as not, no, nor, never and without are deliberately retained because they change the meaning of customer complaints. Common contractions such as can't and didn't are expanded to preserve negation. This helps distinguish statements such as refund received from refund not received.

## 2. Bag of Words and TF-IDF

| matrix | vocabulary size | shape | zero cells % |
|---|---|---|---|
| Bag of Words | 175 | 900 x 175 | 96.01 |
| TF-IDF | 175 | 900 x 175 | 96.01 |

Ticket `T0545`: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Terms after preprocessing: promis, refund, noth, come, account, disappoint

- tf = 1 / 6 = 0.166667
- idf = ln(900 / 129) = 1.942582
- tf-idf = 0.166667 x 1.942582 = 0.323764

`tfidf_manual(corpus, 0, "refund")` returns 0.323764.

Highest-scoring terms of this ticket (up to five):

| term | tf-idf |
|---|---|
| come | 0.597253 |
| noth | 0.597253 |
| promis | 0.468902 |
| account | 0.435457 |
| disappoint | 0.423286 |

## 3. Tickets per category

| category | tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + logistic regression (held-out test)

| category | precision | recall | F1 | tickets |
|---|---|---|---|---|
| app_or_account | 0.9333 | 0.9333 | 0.9333 | 30 |
| food_quality | 1.0 | 0.9 | 0.9474 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0 | 0.9677 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9333 | 0.9333 | 0.9333 | 30 |

Macro-F1: 0.9443

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 27 | 0 | 0 | 1 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 1 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 1 | 28 |

## 5. Classifier 2: sentence embeddings + PyTorch network (held-out test)

| category | precision | recall | F1 | tickets |
|---|---|---|---|---|
| app_or_account | 1.0 | 1.0 | 1.0 | 30 |
| food_quality | 1.0 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0 | 0.9667 | 0.9831 | 30 |
| payment_failure | 1.0 | 1.0 | 1.0 | 30 |
| refund_status | 0.9355 | 0.9667 | 0.9508 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0 | 0.9836 | 30 |

Macro-F1: 0.9834

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 0 | 0 | 29 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 0 | 29 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Setup: Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6); CrossEntropyLoss on raw logits; Adam with learning rate 0.001; 150 full-batch epochs. Dropout is the regularization, because the training set is small and it stops the network relying on a few embedding values.

| epoch | training loss |
|---|---|
| 10 | 1.690771 |
| 20 | 1.52382 |
| 30 | 1.300682 |
| 40 | 1.041243 |
| 50 | 0.799242 |
| 60 | 0.582544 |
| 70 | 0.436307 |
| 80 | 0.328426 |
| 90 | 0.254478 |
| 100 | 0.217585 |
| 110 | 0.179446 |
| 120 | 0.16101 |
| 130 | 0.135233 |
| 140 | 0.124336 |
| 150 | 0.109335 |

Loss fell from 1.690771 at epoch 10 to 0.109335 at epoch 150, so the network fits the training tickets. Train macro-F1 is 0.9809 against 0.9376 on validation (gap 0.0433), which suggests some overfitting.

## 6. Comparison and errors

| category | TF-IDF F1 | Embedding F1 |
|---|---|---|
| app_or_account | 0.9333 | 1.0 |
| food_quality | 0.9474 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 1.0 |
| refund_status | 0.9333 | 0.9508 |
| wrong_or_missing_item | 0.9333 | 0.9836 |
| macro-F1 | 0.9443 | 0.9834 |

| classifier | ticket | true | predicted | likely cause |
|---|---|---|---|---|
| Embedding | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665 | late_delivery | refund_status | second, distracting complaint in the same ticket |
| Embedding | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | second, distracting complaint in the same ticket |
| Embedding | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | second, distracting complaint in the same ticket |
| TF-IDF | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | wrong_or_missing_item | refund_status | second, distracting complaint in the same ticket |
| TF-IDF | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | second, distracting complaint in the same ticket |

Validation macro-F1: TF-IDF 0.9312; embedding network 0.9376. Chosen for routing: **embedding network**, selected using validation macro-F1 only. The final test scores above are reported after this selection and were not used to choose the router.

## 7. Evaluation protocol and limitations

The dataset contains 900 synthetic single-label tickets, with 150 tickets per category. A stratified 64/16/20 split produces 576 training, 144 validation and 180 final test tickets (96/24/30 per category). The initial development/test split uses random_state=42 and the training/validation split uses random_state=43; the neural network uses torch.manual_seed(42). The classifier TF-IDF pipeline is fitted on training tickets only. The separate corpus-wide Bag-of-Words and TF-IDF table is descriptive analysis and is not used to train or select the classifier. Sentence embeddings use the pretrained all-MiniLM-L6-v2 encoder with 384 dimensions; the encoder is not fine-tuned on ticket labels. The final test set is reserved for reporting after model selection on validation macro-F1. The confidence returned by the prediction function is an uncalibrated model score and should not be interpreted as a verified probability of correctness. The dataset is synthetic, so these results do not establish performance on real customer tickets. Some tickets contain multiple complaints but have one assigned category; a production system may need multilabel classification or a clearly defined primary-intent annotation policy.
