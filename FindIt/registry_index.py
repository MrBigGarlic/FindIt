"""Reuse vectors for the bundled, synthetic found-item registry. Unrecognised inputs are re-encoded."""
from pathlib import Path
import hashlib
import json
import os
import platform
import tempfile
import zipfile

import numpy as np

ASSET = Path(__file__).resolve().parent / 'data' / 'registry_embeddings.npz'
FORMAT = 'minilm-int8-maskmean-l2-single-128-v1'


def text_key(texts):
    packed = json.dumps(list(texts), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(packed).hexdigest()


def encoder_key(model):
    import onnxruntime
    import tokenizers
    key = [FORMAT, onnxruntime.__version__, tokenizers.__version__, platform.machine(), platform.system()]
    for name in ('model_quantized.onnx', 'tokenizer.json'):
        with (model/name).open('rb') as stream:
            key.append(hashlib.file_digest(stream, 'sha256').hexdigest())
    return key


def record_vectors(texts, model_dir, encode):
    if not os.environ.get('FINDIT_IGNORE_SHIPPED_INDEX') and ASSET.is_file():
        try:
            with np.load(ASSET, allow_pickle=False) as asset:
                meta = json.loads(asset['manifest'].item())
                if meta['texts'] == text_key(texts) and meta['encoder'] == encoder_key(model_dir):
                    vectors = asset['vectors']
                    if (vectors.shape == (len(texts), 384) and vectors.dtype == np.float32
                            and hashlib.sha256(vectors.tobytes()).hexdigest() == meta['vectors']):
                        return vectors
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            pass
    return np.stack([encode(text) for text in texts])


def build():
    import argparse
    from retrieval import Dense, content_text
    p = argparse.ArgumentParser(description='Build the optional offline index from found records.')
    p.add_argument('--model-dir', type=Path,
                   default=Path(os.environ.get('FINDIT_MODEL_DIR', Path.home()/'.cache'/'findit-minilm')))
    args = p.parse_args()
    rows = json.loads((ASSET.parent/'records.json').read_text())
    records = sorted((r for r in rows if r['split']=='test'), key=lambda r:r['id'])
    texts = [content_text(r['text']) for r in records]
    os.environ['FINDIT_IGNORE_SHIPPED_INDEX'] = '1'
    vectors = Dense(texts, args.model_dir).vectors
    if vectors.shape != (len(records), 384):
        raise RuntimeError('Unexpected encoder shape')
    manifest = dict(texts=text_key(texts), encoder=encoder_key(args.model_dir),
                    vectors=hashlib.sha256(vectors.tobytes()).hexdigest())
    with tempfile.NamedTemporaryFile(dir=ASSET.parent, suffix='.npz', delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, manifest=json.dumps(manifest), vectors=vectors)
        tmp.replace(ASSET)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'{len(records)} found-record vectors written to {ASSET.name}.')

if __name__ == '__main__':
    build()
