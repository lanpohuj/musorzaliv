#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--check" ]; then
    .venv-twitch/bin/python -c '
import json
from pipeline.dub_acoustics import installation_status
status = installation_status()
print(json.dumps(status, ensure_ascii=False))
raise SystemExit(not status["ready"])
'
    exit
fi

model_dir=".local-data/dub-ctc"
mkdir -p "$model_dir/gigaam"

fetch_asset() {
    local url="$1" target="$2" digest="$3" stage
    if [ -f "$target" ] && printf '%s  %s\n' "$digest" "$target" | shasum -a 256 -c -s; then
        return
    fi
    stage="$(mktemp "$target.partial.XXXXXX")"
    if ! curl --fail --silent --show-error --location --retry 2 "$url" -o "$stage" ||
       ! printf '%s  %s\n' "$digest" "$stage" | shasum -a 256 -c -; then
        rm -f "$stage"
        return 1
    fi
    mv "$stage" "$target"
}

ctc_url="https://huggingface.co/onnx-community/wav2vec2-large-xlsr-53-russian-ONNX/resolve/df5ba1d9e0f9a34c44eec437b441f4ae43c842eb"
gigaam_url="https://huggingface.co/nocmt/GigaAM-v3-E2E-CTC-int8-ONNX/resolve/0928919f7df949871b507e16497b9e8cff7d0c6b"
fetch_asset "$ctc_url/onnx/model_int8.onnx" "$model_dir/model.onnx" cbdb8961f4eea83fce782311e3ab6d6581aeceeb8caefa44518a9e73ed35d18a
fetch_asset "$ctc_url/vocab.json" "$model_dir/vocab.json" 94af9bc439fe8a64657b1898505fe2bd1a78e2ef8ad24b7dbdc3c6f921cf0953
fetch_asset "$gigaam_url/model.int8.onnx" "$model_dir/gigaam/model.int8.onnx" 784d77aaa7a0899a247e72c71d667792087ee4dec985db1f57961767a5f6014f
fetch_asset "$gigaam_url/tokens.txt" "$model_dir/gigaam/tokens.txt" 142de7570b3de5b3035ce111a89c228e80e6085273731d944093ddf24fa539cd
if ! .venv-twitch/bin/python -c 'import sherpa_onnx; from importlib.metadata import version; assert version("sherpa-onnx") == "2.0.3"'; then
    .venv-twitch/bin/python -m pip install sherpa-onnx==2.0.3
fi
