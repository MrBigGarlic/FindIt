"""Fetch and verify the pinned FindIt sentence encoder (no reports leave the device)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
FILES = {
    "onnx/model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path,
                        default=Path(os.environ.get("FINDIT_MODEL_DIR", Path.home()/".cache"/"findit-minilm")))
    parser.add_argument("--mirror", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for relative, expected in FILES.items():
        target = args.directory / Path(relative).name
        if target.is_file() and digest(target) == expected:
            print("Verified", target)
            continue
        if args.verify_only:
            raise SystemExit(f"Missing or invalid file: {target}")
        url = f"https://{args.mirror}/{REPO}/resolve/{REVISION}/{relative}"
        with tempfile.TemporaryDirectory(dir=args.directory) as tmpdir:
            downloaded = Path(tmpdir) / "download"
            with urlopen(url, timeout=120) as response, downloaded.open("wb") as fh:
                shutil.copyfileobj(response, fh)
            if digest(downloaded) != expected:
                raise SystemExit(f"Checksum mismatch: {relative}")
            downloaded.replace(target)
        print("Installed", target)


if __name__ == "__main__":
    main()
