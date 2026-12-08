"""Private, dependency-free evidence retrieval and evaluation."""
import argparse
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
STOP = set("a an and are as at be by can do does for from how i in into is it may much must of on or that the their there to up was what when where which who with you your".split())
MAX_QUERY = 500


def words(s):
    return [w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold())
            if w not in STOP]


def grams(tokens):
    return {f"^{w}$"[i:i+3] for w in tokens for i in range(len(w))}


@dataclass(frozen=True)
class Span:
    doc_id: str
    title: str
    text: str
    start: int
    end: int
    first_line: int
    last_line: int


def segments(doc):
    text = doc["text"]
    for match in re.finditer(r"[^\n]+?(?:[.!?](?=\s|$)|(?=\n|$))", text):
        s = match.group()
        start = match.start() + len(s) - len(s.lstrip())
        end = match.start() + len(s.rstrip())
        if start < end:
            yield Span(doc["id"], doc["title"], text[start:end], start, end,
                       text.count("\n", 0, start)+1, text.count("\n", 0, end-1)+1)


class Index:
    def __init__(self, docs):
        self.spans = [span for doc in docs for span in segments(doc)]
        if not self.spans:
            raise ValueError("Corpus contains no passages")
        self.lex = [Counter(words(s.text)) for s in self.spans]
        self.lengths = [sum(bag.values()) for bag in self.lex]
        self.mean = max(1, sum(self.lengths) / len(self.lengths))
        self.word_df = Counter(t for bag in self.lex for t in bag)
        trigram_sets = [grams(bag) for bag in self.lex]
        gram_df = Counter(g for bag in trigram_sets for g in bag)
        self.idf = {g: 1 + math.log((len(self.spans)+1)/(df+1)) for g, df in gram_df.items()}
        self.vectors = [self.vector(bag) for bag in trigram_sets]

    def vector(self, tokens):
        vec = {g: self.idf[g] for g in tokens if g in self.idf}
        norm = math.sqrt(sum(v*v for v in vec.values())) or 1
        return {g: v/norm for g,v in vec.items()}

    def query(self, question, top=5):
        if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUERY:
            raise ValueError("Question must be 1–500 characters")
        if not 1 <= top <= 20:
            raise ValueError("Result limit must be 1–20")
        tokens = set(words(question))
        query_vec = self.vector(grams(tokens))
        ranked = []
        n = len(self.spans)
        for span, bag, length, vec in zip(self.spans, self.lex, self.lengths, self.vectors):
            overlap = tokens & bag.keys()
            bm25 = 0.0
            for t in sorted(overlap):
                idf = math.log1p((n-self.word_df[t]+.5)/(self.word_df[t]+.5))
                bm25 += idf*bag[t]*2.2/(bag[t]+1.2*(.25+.75*length/self.mean))
            cosine = sum(vec.get(g, 0)*query_vec[g] for g in sorted(query_vec))
            score = .62*bm25/(bm25+3) + .38*cosine
            ranked.append((score, cosine, len(overlap), span))
        ranked.sort(key=lambda hit: (-hit[0], hit[3].doc_id, hit[3].start))
        score, cosine, overlap, first = ranked[0]
        margin = score-ranked[1][0] if len(ranked)>1 else score
        # These are heuristics, not probabilities or entailment checks.
        accepted = score >= .35 and margin >= .035 and (overlap >= 2 or cosine >= .57)
        hits = [{"doc_id": s.doc_id, "title": s.title, "quote": s.text,
                 "start": s.start, "end": s.end, "lines":[s.first_line,s.last_line],
                 "score": round(r, 4)} for r, _, _, s in ranked[:top] if r > 0]
        return {"status": "answered" if accepted else "abstained",
                "answer": first.text if accepted else None,
                "citation": hits[0] if accepted else None,
                "margin": round(margin, 4), "candidates": hits}


def load_index(file):
    docs = json.loads(Path(file).read_text(encoding="utf-8"))
    if not isinstance(docs, list) or not docs or any(
        not isinstance(d, dict) or any(not isinstance(d.get(k), str) or not d[k].strip()
        for k in ("id", "title", "text")) for d in docs
    ):
        raise ValueError("Corpus must be a nonempty JSON list of {id,title,text} strings")
    if len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Corpus document IDs must be unique")
    return Index(docs)


def evaluate(index, dataset):
    cases = json.loads(Path(dataset).read_text(encoding="utf-8"))
    positives, negatives = [], []
    for case in cases:
        result = index.query(case["question"])
        expected = case["evidence"]
        if expected is None:
            negatives.append(result["status"] == "abstained")
        else:
            def match(c):
                return c and (c["doc_id"], c["quote"]) == (expected["doc_id"], expected["quote"])
            rank = next((i for i,c in enumerate(result["candidates"], 1) if match(c)), None)
            positives.append((rank, bool(match(result["citation"]))))
    if not positives or not negatives:
        raise ValueError("Evaluation requires both evidence and out-of-scope cases")
    return {"answerable_questions":len(positives),"unanswerable_questions":len(negatives),
            "mrr_at_5":round(sum(1/r for r,_ in positives if r)/len(positives),4),
            "recall_at_3":round(sum(r is not None and r <= 3 for r,_ in positives)/len(positives),4),
            "accepted_exact_citation_rate":round(sum(ok for _,ok in positives)/len(positives),4),
            "unanswerable_abstention_rate":round(sum(negatives)/len(negatives),4)}


def serve(index, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, status=200):
            self.reply(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def valid_host(self):
            return self.headers.get("Host") in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def do_GET(self):
            if not self.valid_host():
                return self.json({"error":"Use the loopback address"}, 403)
            if self.path == "/":
                self.reply((ROOT/"demo.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/healthz":
                self.json({"status":"ok","passages":len(index.spans)})
            else:
                self.json({"error":"Not found"}, 404)

        def do_POST(self):
            if not self.valid_host():
                return self.json({"error":"Use the loopback address"}, 403)
            if self.path != "/api/search":
                return self.json({"error":"Not found"}, 404)
            if self.headers.get_content_type() != "application/json":
                return self.json({"error":"Use application/json"}, 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 4096:
                    return self.json({"error":"Body must be 1–4096 bytes"}, 413)
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                result = index.query(data.get("question"))
            except (ValueError, UnicodeError) as err:
                return self.json({"error":str(err)}, 400)
            self.json(result)

    class Server(ThreadingHTTPServer):
        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(8)
            return sock, address

    with Server(("127.0.0.1", port), Handler) as server:
        print(f"Grounded Docs Lab: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=ROOT/"corpus.json")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--top", type=int, default=5)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", default=ROOT/"evaluation.json")
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        index = load_index(args.corpus)
        if args.command == "serve":
            serve(index, args.port)
            return 0
        data = (evaluate(index, args.dataset) if args.command == "eval"
                else index.query(args.question, args.top))
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, TypeError, KeyError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
