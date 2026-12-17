import math
import unittest

from src.text import clean_text, preprocess, tfidf_manual


class TextProcessingTests(unittest.TestCase):
    def test_negation_words_are_preserved(self):
        tokens = preprocess("no nor not never without")
        for word in ("no", "nor", "not", "never", "without"):
            self.assertIn(word, tokens)

    def test_common_contractions_preserve_negation(self):
        for sentence in (
            "I didn't receive my refund",
            "I can't access my account",
            "I won't receive the refund",
            "This isn't resolved",
        ):
            self.assertIn("not", preprocess(sentence))

    def test_positive_and_negative_sentences_remain_distinct(self):
        positive = preprocess("I received my refund")
        negative = preprocess("I did not receive my refund")
        self.assertNotIn("not", positive)
        self.assertIn("not", negative)

    def test_clean_text_removes_urls_and_order_ids(self):
        result = clean_text(
            "My order #ORD001234 is late; see https://example.com/help @support"
        )
        self.assertNotIn("ord001234", result)
        self.assertNotIn("https", result)
        self.assertNotIn("support", result)

    def test_manual_tfidf_for_rare_negation(self):
        corpus = [
            "I did not receive my refund",
            "I received my refund",
        ]
        expected = (1 / 4) * math.log(2)
        self.assertAlmostEqual(tfidf_manual(corpus, 0, "not"), expected, places=10)


if __name__ == "__main__":
    unittest.main()
