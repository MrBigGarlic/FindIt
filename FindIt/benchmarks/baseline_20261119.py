"""Local FindIt rankers. Only text and four explicitly supplied fields affect scores."""
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np


def _terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    counts = Counter()
    for word in re.findall(r"[a-z0-9]+", text):
        counts["word:" + word] += 1
        padded = "^" + word + "$"
        counts.update("tri:" + padded[i:i+3] for i in range(len(padded)-2))
    return counts


class Lexical:
    """Word and subword TF-IDF cosine, fit using the searchable registry alone."""
    def __init__(self, texts):
        tokenized = [_terms(text) for text in texts]
        freq = Counter(term for bag in tokenized for term in bag)
        self.idf = {term: math.log((1 + len(texts)) / (1 + df)) + 1 for term, df in freq.items()}
        self.postings = defaultdict(list)
        self.size = len(texts)
        for i, bag in enumerate(tokenized):
            for term, weight in self.vector(bag).items():
                self.postings[term].append((i, weight))

    def vector(self, bag):
        weights = {term: (1 + math.log(count)) * self.idf[term]
                   for term, count in bag.items() if term in self.idf}
        norm = math.sqrt(sum(v*v for v in weights.values()))
        return {term: w / norm for term, w in weights.items()} if norm else {}

    def scores(self, text):
        result = np.zeros(self.size, dtype=np.float64)
        for term, qweight in self.vector(_terms(text)).items():
            for i, dweight in self.postings[term]:
                result[i] += qweight * dweight
        return result


class Dense:
    """Frozen, int8 multilingual MiniLM with masked mean pooling and cosine."""
    def __init__(self, texts, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = Path(model_dir or os.environ.get("FINDIT_MODEL_DIR") or
                    Path.home() / ".cache" / "findit-minilm")
        if not all((path / f).is_file() for f in ("model_quantized.onnx", "tokenizer.json")):
            raise FileNotFoundError(f"Download the two model files using setup_model.py. Model path: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        ort.disable_telemetry_events()
        self.session = ort.InferenceSession(str(path / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.no_padding()
        self.vectors = np.stack([self.encode(text) for text in texts])

    def encode(self, text):
        tokens = self.tokenizer.encode(text)
        inputs = {name: np.asarray([values], dtype=np.int64) for name, values in (
            ("input_ids", tokens.ids), ("attention_mask", tokens.attention_mask),
            ("token_type_ids", tokens.type_ids))}
        hidden = self.session.run(["last_hidden_state"], inputs)[0][0]
        mask = inputs["attention_mask"][0].astype(np.float32)[:, None]
        mean = (hidden * mask).sum(axis=0) / max(mask.sum(), 1)
        return mean / max(np.linalg.norm(mean), 1e-12)

    def scores(self, text):
        return (self.vectors @ self.encode(text)).astype(np.float64)


def _metadata(query, record):
    # A missing field contributes neutral 0.5 to the four-field mean.
    score = 0.0
    evidence = {}
    for field in ("category", "colour", "location", "day"):
        q, r = query.get(field), record.get(field)
        if q is None or r is None or q == "" or r == "":
            score += 0.5
            continue
        if field == "day":
            distance = abs(float(q) - float(r))
            value = max(0., 1. - distance / 2.)
        else:
            value = float(str(q).strip().casefold() == str(r).strip().casefold())
        score += value
        evidence[field] = {"query": q, "record": r, "agreement": value}
    return score / 4, evidence


class Retriever:
    def __init__(self, records, method="A", model_dir=None):
        self.records = list(records)
        if not self.records:
            raise ValueError("The registry must contain at least one record.")
        ids = [rec["id"] for rec in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError("Registry IDs must be unique.")
        texts = [rec["text"] for rec in self.records]
        self.method = method
        if method == "A":
            self.backend = Lexical(texts)
        elif method == "B":
            self.backend = Dense(texts, model_dir)
        else:
            raise ValueError("Select method A or B.")
        self._prepared_scores = {}

    def prepare_queries(self, queries):
        for query in queries:
            if query["text"] not in self._prepared_scores:
                self._prepared_scores[query["text"]] = self.backend.scores(query["text"])

    def clear_query_cache(self):
        self._prepared_scores.clear()

    def rank(self, query, metadata=True, limit=5):
        text = query["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a non-empty item description.")
        if limit is not None and limit < 0:
            raise ValueError("Candidate limit must be nonnegative.")
        scores = self._prepared_scores.get(text)
        if scores is None:
            scores = self.backend.scores(text)
        ranked = []
        for i, record in enumerate(self.records):
            value = float(np.clip(scores[i], -1, 1))
            meta, evidence = _metadata(query, record) if metadata else (0., {})
            ranked.append({"id": record["id"], "text_score": value,
                           "score": 0.75 * value + 0.25 * meta if metadata else value,
                           "evidence": evidence})
        ranked.sort(key=lambda hit: (-hit["score"], hit["id"]))
        return ranked[:limit]
