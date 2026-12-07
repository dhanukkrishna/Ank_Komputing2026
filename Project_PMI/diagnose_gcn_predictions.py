
import json
import torch
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CHECKPOINT = ROOT / "models" / "gcn_mfcad.pt"
RECOGNITION = ROOT / "outputs" / "3d" / "3d_recognition.json"

# Locate checkpoint if the assumed path is incorrect.
if not CHECKPOINT.exists():
    print("Checkpoint not found at:", CHECKPOINT)
    print("Search results:")
    for p in ROOT.rglob("*.pt"):
        if ".venv" not in str(p):
            print(" ", p)
    raise SystemExit

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

print("\nCHECKPOINT STRUCTURE")
print("=" * 60)

print("Top-level keys:", list(checkpoint.keys())
      if isinstance(checkpoint, dict) else type(checkpoint))

if isinstance(checkpoint, dict):
    config = checkpoint.get("config", {})
    print("\nConfig:")
    print(json.dumps(config, indent=2, default=str))

    state = checkpoint.get("model_state_dict", checkpoint)

    print("\nModel parameter shapes:")
    for name, value in state.items():
        if torch.is_tensor(value):
            print(name, tuple(value.shape))

if not RECOGNITION.exists():
    print("\nRecognition JSON not found:", RECOGNITION)
    raise SystemExit

data = json.loads(RECOGNITION.read_text(encoding="utf-8"))

faces = data.get("faces", [])

print("\nRECOGNITION SUMMARY")
print("=" * 60)
print("Face count:", len(faces))

predictions = []
confidences = []

for face in faces:
    predictions.append(str(face.get("predicted_class", "missing")))
    confidence = face.get("confidence")
    if confidence is not None:
        confidences.append(float(confidence))

from collections import Counter

print("\nPrediction distribution:")
print(Counter(predictions))

if confidences:
    print("\nConfidence statistics:")
    print("Min:", np.min(confidences))
    print("Max:", np.max(confidences))
    print("Mean:", np.mean(confidences))
    print("Std:", np.std(confidences))

print("\nFirst five face records:")
for face in faces[:5]:
    print(json.dumps(face, indent=2)[:2000])
