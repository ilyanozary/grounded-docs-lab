# Grounded Docs Lab: Offline Document Question Answering with Citations

A self-contained Python lab for **extractive document question answering**. Ask a question from the web UI or CLI and get a verbatim source sentence, its document ID, exact character offsets, and line numbers. If the match is weak or ambiguous, the lab abstains. No API key, model download, or external runtime dependency.

> **Who approves a rollback?**  
> “Only the release lead can approve a rollback.”  
> Build and release handbook · line 3

## Try it locally

Requires Python 3.9+. Run from the repository root:

```bash
python grounded.py serve
```

Open [127.0.0.1:8080](http://127.0.0.1:8080). Try **Release rollback** to see a direct answer, then **Out of scope** to see abstention.

```bash
python grounded.py ask "How long are experiment logs retained?"
python grounded.py ask "What is the refund policy for train tickets?"
python grounded.py eval
python -m unittest -v
```

The loopback UI calls the same search engine as the CLI:

```bash
curl -sS http://127.0.0.1:8080/api/search \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who approves a rollback?"}'
```

Use a custom corpus via `python grounded.py --corpus my_docs.json serve`. The UTF-8 JSON format is an array of objects with unique `id`, display `title`, and plain-text `text`. Do not expose the loopback server publicly: it has no authentication and is intended for local demos. Do not commit sensitive documents.

## How it works

1. **Segment:** Split plain text into passages. Each passage stores its original document, 0-based half-open Python character offsets, and 1-based inclusive line numbers.
2. **Rank:** Build corpus-fitted BM25 and binary term-frequency trigram TF-IDF indexes. Combine squashed BM25 and trigram cosine with weights 0.62 and 0.38, respectively. Trigram matches help with variations such as “refund” vs. “refunds.”
3. **Decide:** Withhold the answer when the top score or top-two margin is low, or when there is too little lexical support. The UI shows candidate scores for debugging; scores are not probabilities.
4. **Cite:** Return the exact passage, never a generated paraphrase. A citation can be independently checked by slicing the original string with `text[start:end]`.

## Reproducible evaluation

The bundled benchmark has eight synthetic policy documents (24 passages) and 23 manually labeled questions, including eight unanswerables with several topical distractors. Run `python grounded.py eval` to reproduce:

| Metric | Result |
| --- | ---: |
| MRR@5 on the 15 answerable questions | 0.9222 |
| Recall@3 on answerable questions | 15/15 |
| Answered with exact annotated citation, counting abstention as failure | 12/15 |
| Abstained on unanswerable questions | 8/8 |

False negatives include a library question about “expired book loans” and a volunteer question about “orientation.” These examples illustrate why retrieval quality and final answer coverage are reported separately.

## Scope and limitations

This is **not a generative RAG application or LLM benchmark**. It does not infer across passages, understand all paraphrases, verify entailment, or parse PDFs. The benchmark is small, synthetic, English-only, and not an independent holdout; results do not establish production accuracy. A high lexical match may still be misleading, especially on unfamiliar corpora. The simple passage splitter also treats some punctuation as sentence boundaries, including certain abbreviations.

Built by **Ilya Nozary** · MIT License.
