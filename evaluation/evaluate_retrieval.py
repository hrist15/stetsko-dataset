#!/usr/bin/env python3
"""Run a deterministic lexical retrieval baseline over the pilot evidence corpus."""

import argparse
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("’", "'").replace("ʼ", "'").replace("–", "-")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", value, flags=re.UNICODE)


def evaluate(corpus, questions, cutoffs):
    # Only the evidence text and editor-assigned tags are indexed.
    # Question text, reference answers, topic IDs and qrels never enter the index.
    bags = [Counter(tokenize(row["text_uk"] + " " + " ".join(row["tags"]))) for row in corpus]
    lengths = [sum(bag.values()) for bag in bags]
    average_length = statistics.mean(lengths)
    frequency = Counter(token for bag in bags for token in bag)
    doc_ids = [row["chunk_id"] for row in corpus]
    k1, b = 1.2, 0.75
    query_results = []
    for q in questions:
        gold = set(q["evidence_ids"])
        assert gold and gold.issubset(doc_ids), q["question_id"]
        qtokens = set(tokenize(q["question_uk"]))
        scores = []
        for bag, dl in zip(bags, lengths):
            score = 0.0
            for token in qtokens:
                if token not in bag:
                    continue
                idf = math.log1p((len(bags) - frequency[token] + .5) / (frequency[token] + .5))
                tf = bag[token]
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / average_length))
            scores.append(score)
        ranked = [doc for score, doc in sorted(zip(scores, doc_ids), key=lambda x: (-round(x[0], 12), x[1])) if score > 0]
        first = next((i + 1 for i, doc in enumerate(ranked) if doc in gold), None)
        query_results.append({
            "question_id": q["question_id"],
            "topic_id": q["topic_id"],
            "expected_chunk_ids": sorted(gold),
            "retrieved_chunk_ids_top10": ranked[:10],
            "first_relevant_rank": first,
            "recall": {str(k): len(gold.intersection(ranked[:k])) / len(gold) for k in cutoffs},
            "reciprocal_rank": 1 / first if first else 0,
        })
    return {
        "dataset_version": "0.1.0-rc3",
        "method": "BM25 lexical baseline (k1=1.2, b=0.75)",
        "partition": "development diagnostic",
        "index_fields": ["text_uk", "tags"],
        "corpus_size": len(corpus),
        "question_count": len(query_results),
        "recall": {str(k): statistics.mean(z["recall"][str(k)] for z in query_results) for k in cutoffs},
        "mrr": statistics.mean(z["reciprocal_rank"] for z in query_results),
        "ranking_policy": "Stable chunk-ID tie break; documents with zero score are not retrieved.",
        "queries": query_results,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "evaluation" / "retrieval_results.json")
    args = parser.parse_args()
    result = evaluate(load_jsonl(root / "data" / "corpus.jsonl"), load_jsonl(root / "evaluation" / "retrieval_gold.jsonl"), [1, 3, 5])
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "queries"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
