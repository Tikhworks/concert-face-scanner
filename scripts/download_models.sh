#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models
cd models

if [ -f det_10g.onnx ] && [ -f w600k_r50.onnx ]; then
  echo "Модели det_10g.onnx и w600k_r50.onnx уже скачаны."
  exit 0
fi

echo "Скачиваю InsightFace buffalo_l.zip..."
curl -L -o buffalo_l.zip "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
unzip -o -j buffalo_l.zip "det_10g.onnx" "w600k_r50.onnx"
rm -f buffalo_l.zip
ls -lh det_10g.onnx w600k_r50.onnx
echo "Готово!"
