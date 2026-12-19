#!/usr/bin/env bash
set -euo pipefail

# Clone pterhoer/FaceImageQuality and download the official SER-FIQ ArcFace MXNet weights
# so eval/eval_generated_defense_effect.py can import FaceImageQuality.face_image_quality.SER_FIQ
# directly from the repository root without modifying the evaluator.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIQ_DIR="$PROJECT_ROOT/FaceImageQuality"

if [ ! -d "$FIQ_DIR" ]; then
  git clone https://github.com/pterhoer/FaceImageQuality.git "$FIQ_DIR"
fi

# Ensure package-relative imports and repo-root-relative model paths
python - <<PY
from pathlib import Path
p = Path("$FIQ_DIR/face_image_quality.py")
src = p.read_text()
src = src.replace("from insightface.src import mtcnn_detector", "from .insightface.src import mtcnn_detector")
src = src.replace("from insightface.src import face_preprocess", "from .insightface.src import face_preprocess")
src = src.replace('"./insightface/model/insightface-symbol.json"', '"./FaceImageQuality/insightface/model/insightface-symbol.json"')
src = src.replace('"./insightface/model/insightface-0000.params"', '"./FaceImageQuality/insightface/model/insightface-0000.params"')
src = src.replace('model_folder="./insightface/mtcnn-model/"', 'model_folder="./FaceImageQuality/insightface/mtcnn-model/"')
p.write_text(src)
print("Patched FaceImageQuality/face_image_quality.py for repo-root execution.")
PY

MODEL_DIR="$FIQ_DIR/insightface/model"
mkdir -p "$MODEL_DIR"
if [ ! -f "$MODEL_DIR/insightface-0000.params" ] || [ ! -f "$MODEL_DIR/insightface-symbol.json" ]; then
  echo "Downloading SER-FIQ ArcFace MXNet weights via gdown..."
  gdown 17fEWczMzTUDzRTv9qN3hFwVbkqRD7HE7 -O "$MODEL_DIR/serfiq_model.zip"
  unzip -o "$MODEL_DIR/serfiq_model.zip" -d "$MODEL_DIR"
  rm -f "$MODEL_DIR/serfiq_model.zip"
fi

echo "SER-FIQ setup complete in $FIQ_DIR"
