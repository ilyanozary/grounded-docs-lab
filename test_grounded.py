import json
from pathlib import Path
import subprocess
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from grounded import ROOT, evaluate, load_index


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index(ROOT/"corpus.json")
        cls.docs = {d["id"]:d["text"] for d in json.loads((ROOT/"corpus.json").read_text())}

    def test_exact_quote_and_line_spans(self):
        for span in self.index.spans:
            source = self.docs[span.doc_id]
            self.assertEqual(source[span.start:span.end], span.text)
            self.assertEqual(source.count("\n", 0, span.start)+1, span.first_line)
            self.assertEqual(source.count("\n", 0, span.end-1)+1, span.last_line)

    def test_known_answer(self):
        result = self.index.query("Who approves a rollback?")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citation"]["doc_id"], "build")
        self.assertEqual(result["answer"], "Only the release lead can approve a rollback.")

    def test_off_topic_and_hard_negative(self):
        for question in ("How much does a passport cost?", "What is the refund policy for train tickets?"):
            with self.subTest(question=question):
                result = self.index.query(question)
                self.assertEqual(result["status"], "abstained")
                self.assertIsNone(result["citation"])
                self.assertIsNone(result["answer"])

    def test_validation(self):
        for question in (None, " ", "q" * 501):
            with self.assertRaises(ValueError):
                self.index.query(question)

    def test_evaluation_reference_metrics(self):
        self.assertEqual(evaluate(self.index, ROOT/"evaluation.json"), {
            "answerable_questions":15, "unanswerable_questions":8, "mrr_at_5":.9222,
            "recall_at_3":1.0, "accepted_exact_citation_rate":.8,
            "unanswerable_abstention_rate":1.0,
        })


class PublicEntryPoints(unittest.TestCase):
    def test_cli(self):
        run = subprocess.run([sys.executable, str(ROOT/"grounded.py"), "ask",
                              "Who approves a rollback?"], check=True, text=True,
                              capture_output=True, timeout=10)
        self.assertEqual(json.loads(run.stdout)["citation"]["doc_id"], "build")

    def test_served_demo_and_search_endpoint(self):
        with subprocess.Popen([sys.executable, str(ROOT/"grounded.py"), "serve", "--port", "0"],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as server:
            try:
                base = server.stdout.readline().strip().split()[-1]
                with urlopen(base, timeout=5) as response:
                    self.assertIn(b"Grounded Docs Lab", response.read())
                with urlopen(base+"/healthz", timeout=5) as response:
                    self.assertEqual(json.load(response), {"status":"ok","passages":24})
                def post(payload):
                    req = Request(base+"/api/search", data=json.dumps(payload).encode(),
                                  headers={"Content-Type":"application/json"})
                    with urlopen(req, timeout=5) as response:
                        return json.load(response)
                r = post({"question":"Who approves a rollback?"})
                self.assertEqual(r["answer"], "Only the release lead can approve a rollback.")
                self.assertEqual(post({"question":"What does a new passport cost?"})["status"], "abstained")
                with self.assertRaises(HTTPError) as err:
                    post({"question": []})
                self.assertEqual(err.exception.code, 400)
                with self.assertRaises(HTTPError) as err:
                    urlopen(Request(base+"/healthz", headers={"Host":"external.test"}), timeout=5)
                self.assertEqual(err.exception.code, 403)
            finally:
                server.terminate()
                server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
