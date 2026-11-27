"""Local FindIt demo. Start with python3 demo.py and open the printed address."""
import argparse
import gzip
import json
import math
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore, Lock
from deepseek_review import review, ReviewError
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ("text", "category", "colour", "location", "day")
ASSETS = {"/": "index.html", "/demo.js": "demo.js", "/demo.css": "demo.css"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Demo:
    def __init__(self, root, model_dir=None, engine_type=None):
        if engine_type is None:
            from retrieval import Retriever
            engine_type = Retriever
        self.root = root
        self.model_dir = model_dir
        self.engine_type = engine_type
        self.engines = {}
        self.search_lock = Lock()
        self.review_slot = BoundedSemaphore(2)
        records = read_json(root / "data" / "records.json")
        self.records = {r["id"]: {k: r[k] for k in ("id", *FEATURES)}
                        for r in records if r["split"] == "test"}
        if len(self.records) < 2:
            raise ValueError("The held-out registry must contain at least two records.")
        samples = read_json(root / "data" / "queries.json")
        self.samples = [{k: q[k] for k in FEATURES} for q in samples if q["split"] == "test"]
        self.fields = {field: sorted({r[field] for r in self.records.values() if r[field] is not None}
                                     | {q[field] for q in self.samples if q[field] is not None})
                       for field in ("category", "colour", "location")}
        self.settings_json = json.dumps(self.settings(), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        self.settings_gzip = gzip.compress(self.settings_json, compresslevel=5, mtime=0)

    def settings(self):
        return {"registry_size": len(self.records), "samples": self.samples,
                "fields": self.fields}

    def policy(self, method, metadata):
        path = self.root / "results" / f"{method}_policies.json"
        key = method + ("_fields" if metadata else "_text")
        try:
            entry = read_json(path)[key]["score_gap"]
            limits = {k: float(entry[k]) for k in ("score", "gap")}
            if all(math.isfinite(x) for x in limits.values()) and limits["gap"] >= 0:
                return limits
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def search(self, request):
        if not isinstance(request, dict):
            raise ValueError("Enter a lost-item description.")
        method = request.get("method", "B")
        metadata = request.get("metadata", True)
        if method not in ("A", "B", "D") or type(metadata) is not bool:
            raise ValueError("Choose a valid search mode.")
        text = request.get("text")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
            raise ValueError("Enter a description of 1 to 1,000 characters.")
        q = dict.fromkeys(FEATURES)
        q["text"] = text.strip()
        if metadata:
            for field in self.fields:
                value = request.get(field)
                if value in (None, ""):
                    continue
                if not isinstance(value, str) or len(value) > 100:
                    raise ValueError(f"Use a short text value for {field}.")
                q[field] = value.strip() or None
            day = request.get("day")
            if day not in (None, ""):
                if type(day) is not int or not 0 <= day <= 365:
                    raise ValueError("Day must be a whole number from 0 to 365.")
                q["day"] = day
        local = "B" if method == "D" else method
        policy = self.policy(local, metadata)
        if policy is None:
            return {"status": "unavailable", "message": f"Method {method} has no valid saved score and gap thresholds for this setting. Run its evaluation first.", "candidates": []}
        with self.search_lock:
            if local not in self.engines:
                try:
                    self.engines[local] = self.engine_type(list(self.records.values()), method=local,
                                                            model_dir=self.model_dir)
                except Exception as exc:
                    if method == "A":
                        raise
                    print(f"Method B could not start: {exc}", flush=True)
                    return {"status": "unavailable", "message": "Semantic retrieval could not start. Check the local encoder directory and dependencies. Keyword and fuzzy search is available separately.", "candidates": []}
            ranked = self.engines[local].rank(q, metadata=metadata, limit=5)
        if len(ranked) < 2:
            raise RuntimeError("The retriever returned fewer than two ranked records.")
        score = float(ranked[0]["score"])
        gap = score - float(ranked[1]["score"])
        show = score >= policy["score"] and gap >= policy["gap"]
        selected = ranked
        if method == "D":
            # Tentative browsing explicitly shows the local shortlist. It never spends another call.
            if request.get("browse_tentative") is True:
                show = False
            else:
                fields = FEATURES if metadata else ("text",)
                visible = {k: q[k] for k in fields if q[k] is not None}
                pool = [{k: self.records[row["id"]][k] for k in ("id", *fields)
                         if self.records[row["id"]][k] is not None} for row in ranked]
                if not self.review_slot.acquire(blocking=False):
                    return {"status": "unavailable", "method": method, "message": "DeepSeek is busy. Try again shortly.", "candidates": []}
                try:
                    ids = review(visible, pool)
                except ReviewError as exc:
                    return {"status": "unavailable", "method": method, "message": str(exc), "candidates": []}
                finally:
                    self.review_slot.release()
                indexed = {item["id"]: item for item in ranked}
                selected = [indexed[i] for i in ids]
                show = bool(selected)
        # A user may inspect an ambiguous shortlist manually after a warning.
        browse = request.get("browse_tentative") is True and not show
        status = "matches" if show else "tentative" if browse else "low"
        candidates = []
        if show or browse:
            for item in (ranked if browse else selected)[:5]:
                record = self.records[item["id"]]
                candidates.append({**record, "score": float(item["score"]), "text_score": float(item["text_score"]),
                                   "evidence": item["evidence"] if metadata else []})
        follow_up = None
        if status == "low" and metadata and request.get("allow_follow_up", True) is True:
            from clarify import choose_field
            supplied = [field for field in FEATURES[1:] if q[field] is not None]
            field = choose_field([self.records[hit["id"]] for hit in ranked[:5]], asked=supplied)
            if field in FEATURES[1:] and field not in supplied:
                follow_up = field
        return {"status": status, "method": method, "policy": None if method == "D" else policy, "follow_up": follow_up,
                "score": score, "gap": gap, "candidates": candidates}


class Handler(BaseHTTPRequestHandler):
    def deliver(self, content, mime, status=HTTPStatus.OK, *, vary_encoding=False, compressed=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        if vary_encoding:
            self.send_header("Vary", "Accept-Encoding")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def json(self, obj, status=HTTPStatus.OK):
        self.deliver(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                     "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.path == "/api/settings":
            encodings = {part.strip().lower() for part in self.headers.get("Accept-Encoding", "").split(",")}
            compressed = "gzip" in encodings
            demo = self.server.demo
            content = demo.settings_gzip if compressed else demo.settings_json
            return self.deliver(content, "application/json; charset=utf-8", vary_encoding=True, compressed=compressed)
        if self.path in ASSETS:
            path = ROOT / "ui" / ASSETS[self.path]
            return self.deliver(path.read_bytes(), mimetypes.guess_type(path)[0] + "; charset=utf-8")
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/search":
            return self.send_error(404)
        local_host = self.headers.get("Host", "")
        port = self.server.server_port
        if (local_host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or
                self.headers.get("Origin") not in (None, "http://" + local_host) or
                self.headers.get_content_type() != "application/json"):
            return self.json({"message": "Use the local FindIt page to search."}, HTTPStatus.FORBIDDEN)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16_384:
                return self.json({"message": "Search request is empty or too long."}, HTTPStatus.BAD_REQUEST)
            data = json.loads(self.rfile.read(size))
            try:
                response = self.server.demo.search(data)
            except ValueError as exc:
                return self.json({"message": str(exc)}, HTTPStatus.BAD_REQUEST)
            return self.json(response)
        except (ValueError, UnicodeError):
            return self.json({"message": "Search request could not be read."}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            print(f"Search failed: {exc}", flush=True)
            return self.json({"message": "Search failed; see the local terminal for details."}, HTTPStatus.INTERNAL_SERVER_ERROR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the loopback URL in your browser")
    parser.add_argument("--model-dir", help="Local directory containing the downloaded semantic encoder")
    args = parser.parse_args()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.demo = Demo(ROOT, args.model_dir)
            print(f"FindIt is running at http://127.0.0.1:{server.server_port}/ (Ctrl-C to stop)", flush=True)
            if args.open:
                import webbrowser
                webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"Could not start FindIt: {exc}\n")
