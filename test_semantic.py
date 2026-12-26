import unittest

from semantic import SemanticEngine


class SemanticEngineTests(unittest.TestCase):
    def test_similarity_detects_related_text(self) -> None:
        engine = SemanticEngine(use_sentence_transformer=False)
        score = engine.similarity(
            "The customer received a broken laptop",
            "A laptop was delivered but it was damaged",
        )
        self.assertGreater(score, 0.0)

    def test_search_returns_most_relevant_document(self) -> None:
        engine = SemanticEngine([
            "A refund is issued within five business days.",
            "Shipping usually takes two business days.",
        ], use_sentence_transformer=False)
        results = engine.search("How long does a refund take?")
        self.assertEqual(results[0].index, 0)

    def test_extract_keywords_entities_and_intent(self) -> None:
        engine = SemanticEngine(use_sentence_transformer=False)
        text = "Hello Dr. Smith, your refund for $50 has failed."
        analysis = engine.analyze(text)
        self.assertIn("hello", analysis.keywords)
        self.assertIn("refund", analysis.keywords)
        self.assertIn("Dr. Smith", analysis.entities["person"])
        self.assertIn("$50", analysis.entities["money"])
        self.assertEqual(analysis.intent[0], "complaint")

    def test_related_meanings_and_grammatical_relationships(self) -> None:
        engine = SemanticEngine(use_sentence_transformer=False)
        analysis = engine.analyze("The broken laptop is damaged.")
        self.assertIn("broken", analysis.related_meanings)
        self.assertTrue(analysis.grammatical_relationships)

    def test_similar_memory_retrieval(self) -> None:
        engine = SemanticEngine(use_sentence_transformer=False)
        engine.remember("A broken laptop was returned")
        engine.remember("Shipping took two days")
        results = engine.find_similar_memories("My computer is damaged")
        self.assertEqual(results[0].memory.text, "A broken laptop was returned")


if __name__ == "__main__":
    unittest.main()
