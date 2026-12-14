"""Offline recovery from the locally signed Studio package."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1] / ".local-data" / "source-acoustics"
WEIGHTS = {
    "wav2vec2-en/model.onnx":"1d9a366c27b2966625cd5035ac3db8847c53bba617169912bb251b42975a3a22",
    "wav2vec2-en/vocab.json":"4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5",
    "sherpa-onnx-zipformer-small-en-2023-06-26/encoder-epoch-99-avg-1.int8.onnx":"3a6ac78a31cc2c60ca8c1e2e2f43c878fbbcaf051ada4900e0a42ef8ba53d375",
    "sherpa-onnx-zipformer-small-en-2023-06-26/joiner-epoch-99-avg-1.int8.onnx":"6b183b6ec656e4d3ca6b86d0aeca992dac14df80aae6b416d7c068d0ff2bd4d7",
    "sherpa-onnx-zipformer-small-en-2023-06-26/tokens.txt":"49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
    "sherpa-onnx-zipformer-small-en-2023-06-26/decoder-epoch-99-avg-1.onnx":"1621a13eaa7f6fc52380f025ee2a6a05b56a87754ab5a0f4f580a3928f3467a2",
    "sherpa-onnx-ced-tiny-audio-tagging-2024-04-19/model.int8.onnx":"73aa22e783115f6a4ae169b36089907e07d0fd44795595eddea9c1bfc74cc945",
    "sherpa-onnx-ced-tiny-audio-tagging-2024-04-19/class_labels_indices.csv":"cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
    "sherpa-onnx-spleeter-2stems-fp16/accompaniment.fp16.onnx":"d14cea55793cc531a5875f5f4da08207d1c5ab9292e8e0099a104eecb014fcc0",
    "sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx":"24cef84aedcd1fe87c0b743ef3370ad34dc1fabf6c9014d6128a75a538c7b668",
}


def matches(path, digest):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest
    except OSError:
        return False


def restore(root, bundle, expected=WEIGHTS):
    missing = []
    for name, digest in expected.items():
        dest = root / name
        if matches(dest, digest):
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (bundle / name).open("rb") as source, NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    shutil.copyfileobj(source, out)
                    out.flush()
                    if not matches(temp, digest):
                        missing.append(name)
                        continue
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
        except OSError:
            missing.append(name)
    return missing


if __name__ == "__main__":
    if sys.argv[1] == "package":
        failures = restore(Path(sys.argv[2]), ROOT)
    else:
        failures = restore(ROOT, Path(os.environ["STUDIO_MODEL_BUNDLE"]))
    if failures:
        sys.exit("Не удалось проверить модели: " + ", ".join(failures))
