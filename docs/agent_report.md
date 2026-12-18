# Agent report

## 1. Rule table

| # | Condition (checked in this order) | Tools used | Result |
|---|---|---|---|
| 1 | Message empty or only spaces | none | polite refusal |
| 2 | Order-like ID that is not ORD + 6 digits (and no valid ID) | none | polite refusal |
| 3 | Valid order ID in the message, or a remembered ID when the message is about lateness, delay, waiting or compensation | get_order_details, then check_delay_compensation (whatever the ticket class) | delay and P01 compensation |
| 3a | Order not found | get_order_details only | polite refusal |
| 3b | Rule 3 and the message mentions a refund or risk | also predict_refund_risk | risk score goes in the trace and prompt as an internal note, never in the customer answer |
| 4 | Asks about name or remembered order ("remind me", "my name", "which order") | none (key facts) | answer tagged [MEMORY] |
| 5 | Asks what was said before ("earlier", "did I ask") | none (vector memory recall) | answer tagged [MEMORY] with turn number |
| 6 | Introduces themselves, no question | none | greeting tagged [MEMORY] |
| 7 | Anything else (a policy question) | search_policy | answer from the top policy, or refusal below MIN_SCORE |

Recalled turns exclude earlier questions about the conversation itself. Rules 4 to 6 apply only when the message has no valid order ID. The ticket class is recorded in the trace and in the Thought. It never blocks an order lookup, and rule 7 is the default path when no order is involved.

## 2. Validation behaviour

| case | message | tools called | answer |
|---|---|---|---|
| Malformed order ID | 'Where is ORD00026?' | none | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you check and send it again? |
| Empty message | '   ' | none | Sorry, your message was empty. Please tell me how I can help with your order. |
| Unknown order ID | 'ORD999999 never reached me' | get_order_details | Sorry, I could not find ORD999999 in our records. Please check the order ID and try again. |

## 3. Scripted 12-turn session

Buffer limit: 150 approximated tokens (words). "Tokens" is the size of the buffer view used for that turn, before the turn itself is added.

| turn | user | answer | tools called | buffer tokens | older turns dropped | recalled turns (similarity) | supplied by |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Nice to meet you, Aarav. I have noted that you are from Pune. How can I help with your order? [MEMORY] | none | 0 | no | - | key facts |
| 2 | My order ORD000266 was very late. | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you receive INR 100 wallet credit. [P01] | get_order_details, check_delay_compensation | 27 | no | turn 1 (0.15) | order tools |
| 3 | Will I get any compensation for it? | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you receive INR 100 wallet credit. [P01] | get_order_details, check_delay_compensation | 60 | no | turn 2 (0.11); turn 1 (0.05) | order tools |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 94 | no | turn 2 (0.27); turn 3 (0.22) | policy retrieval |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 147 | no | turn 2 (0.24); turn 3 (0.15) | policy retrieval |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 149 | yes | turn 5 (0.22); turn 2 (0.13) | policy retrieval |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 130 | yes | turn 2 (0.19); turn 3 (0.19) | policy retrieval |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 115 | yes | turn 2 (0.19); turn 7 (0.13) | policy retrieval |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 148 | yes | turn 4 (0.32); turn 7 (0.31) | policy retrieval |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 131 | yes | turn 7 (0.42); turn 9 (0.23) | policy retrieval |
| 11 | Remind me which order I complained about and what is my name? | From my notes, your name is Aarav and the order you mentioned is ORD000266. [MEMORY] | none | 134 | yes | turn 2 (0.49); turn 3 (0.19) | key facts |
| 12 | What did I ask earlier about changing my number? | Earlier, on turn 6, you asked: "How do I change my registered mobile number?" (similarity 0.56). [MEMORY] | none | 120 | yes | turn 6 (0.56); turn 2 (0.24) | vector memory |

Turn 3 was answered from the remembered order (key facts), turn 11 from the key facts after older turns left the buffer view, and turn 12 from vector memory, which recalled turn 6.

## 4. Scenarios

| # | message | tools called | result | expected | match |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation | delay 104, INR 100, P01 | promised 30, actual 134: delay 104, INR 100 | yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation | delay 58, INR 50, P01 | promised 41, actual 99: delay 58, INR 50 | yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation | delay 30, INR 50, P01 | promised 37, actual 67: delay 30, INR 50 | yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation | delay 29, INR 0, P01 | promised 31, actual 60: delay 29, INR 0 | yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation | delay 8, INR 0, P01 | promised 29, actual 37: delay 8, INR 0 | yes |
| 6 | ORD999999 never reached me | get_order_details | Sorry, I could not find ORD999999 in our records. Please check the order ID and try again. | only get_order_details, then refusal | yes |
| 7 | Where is ORD00026? | none | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you check and send it again? | no tool called | yes |
| 8 | How long does a card refund take? | search_policy | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy, P02 cited | yes |

## 5. Single agent or several
I built one agent because every task here is short and the steps depend on each other: classify, look up, compute, answer.
One agent sees the whole conversation, so memory is shared and nothing has to be handed over.
The tools are small functions, so the "specialists" would be single function calls anyway.
Splitting would add hand-offs that can fail and make the trace harder to read.
I would split it when the work grows into different domains, such as payments, delivery and account security.
Each would then have its own tools, rules and access rights.
A router agent would pass the customer ID, order ID, ticket class and a short summary to the right specialist.
The specialist would return a result and its sources, and the router would write the final answer.
