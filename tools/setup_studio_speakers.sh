#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=.venv-twitch/bin/python
model_dir=.local-data/speaker-models
runtime_dir=.local-data/speaker-runtime
if [ ! -x "$python" ]; then
    echo "Сначала запустите Twitch Studio, чтобы создать окружение Python 3.12."
    exit 1
fi

mkdir -p "$model_dir" "$runtime_dir"
tmp_dir="$(mktemp -d "$model_dir/.bootstrap.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

validate() {
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c - >/dev/null
}

segmentation=220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079
embedding=f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498
release=https://github.com/k2-fsa/sherpa-onnx/releases/download

if [ ! -f "$model_dir/segmentation.onnx" ]; then
    curl -fLsS "$release/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" -o "$tmp_dir/segmentation.tar.bz2"
    tar -xOf "$tmp_dir/segmentation.tar.bz2" sherpa-onnx-pyannote-segmentation-3-0/model.onnx > "$tmp_dir/segmentation.onnx"
    validate "$segmentation" "$tmp_dir/segmentation.onnx"
    mv -n "$tmp_dir/segmentation.onnx" "$model_dir/segmentation.onnx"
fi
validate "$segmentation" "$model_dir/segmentation.onnx"

if [ ! -f "$model_dir/embedding.onnx" ]; then
    curl -fLsS "$release/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" -o "$tmp_dir/embedding.onnx"
    validate "$embedding" "$tmp_dir/embedding.onnx"
    mv -n "$tmp_dir/embedding.onnx" "$model_dir/embedding.onnx"
fi
validate "$embedding" "$model_dir/embedding.onnx"

if [ ! -d "$runtime_dir/sherpa_onnx-2.0.3.dist-info" ]; then
    "$python" -m pip install --target "$runtime_dir" sherpa-onnx==2.0.3
fi
"$python" -c 'from pipeline.speaker_diarization import load_models; assert load_models() is not None'
echo "Локальное распознавание говорящих готово."
