import unittest
from unittest.mock import patch

from agents import qa


class QAFallbackTests(unittest.TestCase):
    def test_answer_question_prefers_article_section_from_source_text(self):
        class FakeDoc:
            def __init__(self, content):
                self.page_content = content

        class FakeRetriever:
            def invoke(self, _query):
                return [FakeDoc("Some unrelated legal content about article 132")]

        class FakeDB:
            def as_retriever(self, **kwargs):
                return FakeRetriever()

        source_text = "Right to Equality\n14. The State shall not deny to any person equality before the law or the equal protection of the laws within the territory of India."

        with patch.object(qa, "FAISS") as fake_faiss, patch.object(qa, "client") as fake_client, patch.object(qa, "_read_source_text", return_value=source_text):
            fake_faiss.load_local.return_value = FakeDB()
            fake_client.models.generate_content.side_effect = Exception("quota exhausted")

            answer = qa.answer_question("What is Article 14?")

        self.assertIn("equality before the law", answer.lower())
        self.assertIn("the state shall not deny", answer.lower())

    def test_answer_question_uses_document_fallback_when_gemini_fails(self):
        class FakeDoc:
            def __init__(self, content):
                self.page_content = content

        class FakeRetriever:
            def invoke(self, _query):
                return [FakeDoc("Article 14 guarantees equality before the law and equal protection of the laws.")]

        class FakeDB:
            def as_retriever(self, **kwargs):
                return FakeRetriever()

        with patch.object(qa, "FAISS") as fake_faiss, patch.object(qa, "client") as fake_client:
            fake_faiss.load_local.return_value = FakeDB()
            fake_client.models.generate_content.side_effect = Exception("quota exhausted")

            answer = qa.answer_question("What is Article 14?")

        self.assertIn("equality before the law", answer.lower())
        self.assertIn("article 14", answer.lower())


if __name__ == "__main__":
    unittest.main()
