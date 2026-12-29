import unittest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from app.main import app,index
from app.answer import respond
from app.evaluate import evaluate
class Model:
    def __init__(self,ids):self.ids=ids
    def with_structured_output(self,schema,method):
        return RunnableLambda(lambda _:schema(sentence_ids=self.ids))
class TestRag(unittest.TestCase):
    def test_retrieval_evaluation(self):
        self.assertEqual(evaluate()["correct"],evaluate()["total"])
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get("/health").status_code,200)
        a=c.post("/ask",json={"question":"How do I handle duplicate orders?"}).json()
        self.assertTrue(a["sources"])
        self.assertIn("duplicates.md",[s["source"] for s in a["sources"]])
        self.assertEqual(c.post("/ask",json={"question":"Capital of Iceland?"}).json()["status"],"abstained")
    def test_llm_citations(self):
        bad=respond(index(),"duplicate orders","local-llm",Model(["S99.1"]))
        self.assertEqual(bad["status"],"needs_review")
        good=respond(index(),"duplicate orders","local-llm",Model(["S1.1"]))
        self.assertEqual(good["status"],"answered")
