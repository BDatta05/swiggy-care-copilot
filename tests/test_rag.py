import unittest

from src.rag import expand_query, is_policy_question
from src.llm import answer, mock_llm, REFUSAL


class RAGScopeTests(unittest.TestCase):

    def setUp(self):
        self.policy_questions = [
            ("P01", "My food reached after an hour, do I get anything for the wait?"),
            ("P02", "How long until the money is back in my bank account after cancelling?"),
            ("P03", "They forgot to include my raita"),
            ("P04", "The biryani was stone cold and soggy when it arrived"),
            ("P05", "Amount debited from my UPI but the order did not go through"),
            ("P06", "Can I pay by cash for a 3000 rupee order?"),
            ("P07", "I changed my mind right after placing the order, any charge?"),
            ("P08", "Can I use two coupons together?"),
            ("P09", "I got a new SIM and need to update my registered number"),
            ("P10", "The app freezes whenever I open the cart"),
            ("P11", "Do Gold members pay delivery fee on small orders?"),
            ("P12", "Nobody solved my issue for three days, who do I talk to?"),
            ("P01", "The food turned up long after the app's delivery estimate. Is any goodwill credit applied?"),
            ("P02", "My cancellation has been approved, and I paid by debit card. When should the funds be returned?"),
            ("P03", "The combo arrived without its dessert. Can you replace just that part?"),
            ("P04", "The drink spilled in the delivery bag and soaked the rest of the meal. What can I claim?"),
            ("P05", "I completed a UPI payment, but the app never generated an order number. Will it reverse?"),
            ("P06", "My bill is 2250 rupees and I prefer to hand the rider cash. Is that allowed?"),
            ("P07", "I accidentally submitted checkout and need to stop the order before it reaches the kitchen."),
            ("P08", "The app accepts my first voucher but rejects the next one. Can both be redeemed?"),
            ("P09", "I have lost access to the old number linked to my profile. How is the number changed?"),
            ("P10", "Whenever I launch the application, the screen remains white and unusable."),
            ("P11", "As a Gold member, should a 175 rupee order include a delivery charge?"),
            ("P12", "The care team has not replied to my case for 55 hours. Can it be moved to a higher team?"),
        ]

        self.unrelated_questions = [
            "What is the capital of Australia?",
            "Recommend a good laptop under 60000 rupees.",
            "How do I invest in mutual funds?",
            "How can I reset my laptop's BIOS password?",
            "Can you compare the nutritional value of oats and rice?",
            "What is the weather forecast in Siliguri tomorrow?",
            "Will it rain before my food delivery arrives?",
            "How many calories are in a restaurant's biryani?",
            "Can you explain what UPI stands for?",
            "How do I update the phone number with my mobile network provider?",
            "Can you compare the nutritional value of restaurant meals?",
            "How do I make a promotional video for my restaurant?",
            "What is the best way to organise a food delivery business?",
            "What are the opening hours of museums in Kolkata?",
            "Write a Python function to sort a list.",
        ]

    def test_supported_questions_are_in_scope(self):
        for policy_id, query in self.policy_questions:
            with self.subTest(policy=policy_id, query=query):
                self.assertTrue(is_policy_question(query))

    def test_supported_questions_return_correct_policy_citations(self):
        for policy_id, query in self.policy_questions:
            with self.subTest(policy=policy_id, query=query):
                result = answer(query)
                self.assertTrue(
                    result.endswith(f"[{policy_id}]"),
                    msg=f"Expected [{policy_id}], received: {result}"
                )

    def test_unrelated_questions_are_out_of_scope(self):
        for query in self.unrelated_questions:
            with self.subTest(query=query):
                self.assertFalse(is_policy_question(query))

    def test_unrelated_questions_are_refused_before_retrieval(self):
        for query in self.unrelated_questions:
            with self.subTest(query=query):
                self.assertEqual(answer(query), REFUSAL)

    def test_query_expansion_handles_customer_paraphrases(self):
        cases = [
            (
                "The food turned up long after the app's delivery estimate.",
                "delivery compensation",
            ),
            (
                "The combo arrived without its dessert.",
                "missing or incorrect item",
            ),
            (
                "My support case has been waiting for several days without resolution.",
                "senior care executive",
            ),
            (
                "Following cancellation, when should the money reappear in my bank?",
                "approved refund",
            ),
        ]

        for query, expected_term in cases:
            with self.subTest(query=query):
                self.assertIn(expected_term, expand_query(query))

    def test_mock_answer_cites_policy_and_uses_context(self):
        prompt = (
            "Question: What happens when an item is missing?\n"
            "\n## Context\n"
            "[P03] A missing item must be reported within 2 hours of delivery. "
            "Care can refund the affected item or arrange a replacement.\n"
            "\n## Constraint\nAnswer only from context."
        )
        result = mock_llm(prompt)

        self.assertIn("missing item", result)
        self.assertTrue(result.endswith("[P03]"))

    def test_mock_answer_refuses_missing_context(self):
        prompt = (
            "Question: What is the capital of Australia?\n"
            "\n## Context\nINSUFFICIENT CONTEXT"
            "\n## Constraint\nAnswer only from context."
        )
        self.assertEqual(mock_llm(prompt), REFUSAL)


if __name__ == "__main__":
    unittest.main()
