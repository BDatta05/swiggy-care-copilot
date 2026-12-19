# Text classification report

## 1. Cleaning examples

| original | cleaned |
|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help |
| where is my refund, it has been 4 days since the cancellation | where is my refund it has been days since the cancellation |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |

I chose Porter stemming. Words where it differs from lemmatization (verb form):

| word | stem (chosen) | lemma |
|---|---|---|
| delivered | deliv | deliver |
| received | receiv | receive |
| charged | charg | charge |

Routing only needs different forms of a word to match each other, not to be readable words. Stemming does that, is fast, and needs no dictionary download when the system runs.

## 2. Bag of Words and TF-IDF

| matrix | vocabulary size | shape | zero cells % |
|---|---|---|---|
| Bag of Words | 170 | 900 x 170 | 96.13 |
| TF-IDF | 170 | 900 x 170 | 96.13 |

Ticket `T0545`: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Terms after preprocessing: promis, refund, come, account, disappoint

- tf = 1 / 5 = 0.200000
- idf = ln(900 / 129) = 1.942582
- tf-idf = 0.200000 x 1.942582 = 0.388516

`tfidf_manual(corpus, 0, "refund")` returns 0.388516.

Highest-scoring terms of this ticket (up to five):

| term | tf-idf |
|---|---|
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

## 3. Tickets per category

| category | tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + logistic regression

| category | precision | recall | F1 | tickets |
|---|---|---|---|---|
| app_or_account | 0.9032 | 0.9333 | 0.918 | 30 |
| food_quality | 1.0 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0 | 0.9677 | 30 |
| refund_status | 1.0 | 0.9 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

Macro-F1: 0.9500

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: sentence embeddings + PyTorch network

| category | precision | recall | F1 | tickets |
|---|---|---|---|---|
| app_or_account | 0.9375 | 1.0 | 0.9677 | 30 |
| food_quality | 1.0 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0 | 0.9333 | 0.9655 | 30 |
| payment_failure | 1.0 | 1.0 | 1.0 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0 | 0.9836 | 30 |

Macro-F1: 0.9722

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 28 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Setup: Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6); CrossEntropyLoss on raw logits; Adam with learning rate 0.001; 150 full-batch epochs. Dropout is the regularization, because the training set is small and it stops the network relying on a few embedding values.

| epoch | training loss |
|---|---|
| 10 | 1.691476 |
| 20 | 1.523943 |
| 30 | 1.301206 |
| 40 | 1.048865 |
| 50 | 0.792412 |
| 60 | 0.584831 |
| 70 | 0.427427 |
| 80 | 0.335157 |
| 90 | 0.264972 |
| 100 | 0.218717 |
| 110 | 0.193396 |
| 120 | 0.166954 |
| 130 | 0.146197 |
| 140 | 0.136945 |
| 150 | 0.12645 |

Loss fell from 1.691476 at epoch 10 to 0.12645 at epoch 150, so the network fits the training tickets. Train macro-F1 is 0.9778 against 0.9722 on test (gap 0.0056), which suggests little overfitting.

## 6. Comparison and errors

| category | TF-IDF F1 | Embedding F1 |
|---|---|---|
| app_or_account | 0.918 | 0.9677 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9655 |
| payment_failure | 0.9677 | 1.0 |
| refund_status | 0.9474 | 0.9333 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| macro-F1 | 0.95 | 0.9722 |

The embedding network's macro-F1 is 0.9722 against 0.9500 for TF-IDF. Its biggest per-class change is on app_or_account (+0.0497) and its smallest on refund_status (-0.0141). Embeddings capture meaning, so they cope better when the same complaint is worded differently.

| classifier | ticket | true | predicted | likely cause |
|---|---|---|---|---|
| Embedding | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665 | late_delivery | refund_status | second, distracting complaint in the same ticket |
| Embedding | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | second, distracting complaint in the same ticket |
| Embedding | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | second, distracting complaint in the same ticket |
| Embedding | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | second, distracting complaint in the same ticket |
| Embedding | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | second, distracting complaint in the same ticket |

Chosen for routing: **embedding network**. It has the higher test macro-F1. This choice was made on the test set, so its score is likely a little optimistic.
