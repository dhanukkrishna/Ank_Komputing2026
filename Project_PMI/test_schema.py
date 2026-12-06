
import json
from pathlib import Path

from src.common.schemas import (
    build_unified_pmi,
    validate_unified_pmi
)

BASE_DIR = Path(__file__).resolve().parent


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load recognition outputs
data_2d = load_json(
    BASE_DIR / "outputs/2d/2d_recognition.json"
)

data_3d = load_json(
    BASE_DIR / "outputs/3d/3d_recognition.json"
)

# Load face graph if available
graph_path = BASE_DIR / "outputs/3d/feature_graph.json"

if graph_path.exists():
    feature_graph = load_json(graph_path)
else:
    feature_graph = {}

# Build unified PMI
unified = build_unified_pmi(
    data_2d,
    data_3d,
    feature_graph
)

# Validate
validate_unified_pmi(unified)

# Save
output_dir = BASE_DIR / "outputs/unified"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "unified_pmi.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(unified, f, indent=4, ensure_ascii=False)

print("\nUnified PMI created successfully!")
print("----------------------------------")
print("2D features:", len(unified["drawing_2d"]["geometric_features"]))
print("2D dimensions:", len(unified["drawing_2d"]["dimensions"]))
print("2D GD&T:", len(unified["drawing_2d"]["gdt_annotations"]))
print("3D faces:", unified["model_3d"]["total_faces"])
print("3D adjacencies:", len(unified["model_3d"]["adjacencies"]))
print("Output:", output_file)
