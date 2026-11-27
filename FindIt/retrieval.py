"""Local FindIt rankers. Only text and four explicitly supplied fields affect scores."""
from collections import Counter, defaultdict
from functools import lru_cache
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


# Common framing in English lost/found reports. Preserve object names, numbers,
# colours, negation and position words such as "left", "front" and "back".
_REPORT_WORDS = frozenset("""
a an the my me i mine as if for it its had has have is was were be can could anyone
someone seen been found lost missing picked handed handed-in in to of from would like
report looking please check entry brought desk report received intake it with and here
details detail identifying distinctive recorded identify remember mislaid item anyone
where might did our their there unfortunately think noticed these that looks appears
owner finder searching recovered reported believe
""".split())
_REPORT_PHRASES = re.compile(
    r"\b(?:front desk entry|front desk|left behind|looking for|brought in|"
    r"picked up|i left (?:my|an|a))\b"
)


def content_text(text):
    """Keep the item description while dropping routine English report wording."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = re.findall(r"[a-z0-9]+", _REPORT_PHRASES.sub(" ", normalized))
    return " ".join(word for word in words if word not in _REPORT_WORDS) or text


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
        from registry_index import record_vectors
        self.vectors = record_vectors(texts, path, self.encode)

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


_FIELDS = ("category", "colour", "location", "day")
_MISSING = (None, "")


class Retriever:
    def __init__(self, records, method="A", model_dir=None):
        # Stable sorting on score later will retain registry-ID order for ties.
        self.records = sorted(records, key=lambda r: r["id"])
        if not self.records:
            raise ValueError("The registry must contain at least one record.")
        if len({r["id"] for r in self.records}) != len(self.records):
            raise ValueError("Registry IDs must be unique.")
        texts = [r["text"] for r in self.records]
        self.method = method
        if method == "A":
            self.backend = Lexical(texts)
        elif method == "B":
            self.backend = Dense([content_text(t) for t in texts], model_dir)
        else:
            raise ValueError("Select method A or B.")

        # Only the text component is cached. Adding a field always re-scores it.
        self._cached_scores = lru_cache(maxsize=64)(self.backend.scores)
        self._prepared_scores = {}  # Explicit batch preparation only.
        self._columns = {}
        for field in _FIELDS:
            values = [r.get(field) for r in self.records]
            if field == "day":
                column = np.array([np.nan if v in _MISSING else float(v) for v in values])
            else:
                column = np.array(["" if v in _MISSING else str(v).strip().casefold() for v in values])
            self._columns[field] = column

    def _encode_key(self, text):
        return content_text(text) if self.method == "B" else text

    def prepare_queries(self, queries):
        for query in queries:
            key = self._encode_key(query["text"])
            if key not in self._prepared_scores:
                self._prepared_scores[key] = self._cached_scores(key)

    def clear_query_cache(self):
        self._prepared_scores.clear()
        self._cached_scores.cache_clear()

    def _field_scores(self, query):
        comparisons = {}
        metadata = np.full(len(self.records), 0.5)
        penalty = np.zeros(len(self.records))
        for field in _FIELDS:
            q = query.get(field)
            if q in _MISSING:
                continue
            column = self._columns[field]
            if field == "day":
                agreement = np.maximum(0.0, 1.0 - np.abs(column - float(q))/2.0)
            else:
                agreement = np.where(column == "", np.nan, column == str(q).strip().casefold())
            # An unobserved field or unavailable record value contributes neutral 0.5.
            metadata += np.nan_to_num(agreement - 0.5) / len(_FIELDS)
            comparisons[field] = agreement
            if self.method == "B" and field in ("category", "colour"):
                penalty += (0.22 if field == "category" else 0.08) * (agreement == 0)
        return metadata, penalty, comparisons

    def rank(self, query, metadata=True, limit=5):
        text = query["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a non-empty item description.")
        if limit is not None and limit < 0:
            raise ValueError("Candidate limit must be nonnegative.")
        key = self._encode_key(text)
        values = self._prepared_scores.get(key)
        if values is None:
            values = self._cached_scores(key)
        values = np.clip(values, -1, 1)
        comparisons = {}
        if metadata:
            fields, penalty, comparisons = self._field_scores(query)
            scores = np.maximum(-1.0, 0.75*values + 0.25*fields - penalty)
        else:
            scores = values
        order = np.argsort(-scores, kind="stable")[:limit]
        ranked = []
        for i in order:
            record = self.records[i]
            evidence = {
                field: {"query": query[field], "record": record[field], "agreement": float(agree[i])}
                for field, agree in comparisons.items() if not np.isnan(agree[i])
            }
            ranked.append({"id": record["id"], "text_score": float(values[i]),
                           "score": float(scores[i]), "evidence": evidence})
        return ranked
