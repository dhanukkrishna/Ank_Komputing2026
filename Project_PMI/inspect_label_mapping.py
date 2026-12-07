
from pathlib import Path

ROOT = Path(r"D:\ank_2026")

SEARCH_TERMS = [
    "raw_to_model",
    "model_to_raw",
    "class_to_idx",
    "idx_to_class",
    "label_to_idx",
    "idx_to_label",
    "class_names",
    "face_truth",
    "num_classes",
    "feature_schema",
]

SKIP_DIRS = {
    ".venv", ".git", "__pycache__",
    "node_modules", "datasets", "outputs",
    "checkpoints", "wandb"
}

EXTENSIONS = {".py", ".ipynb", ".json", ".yaml", ".yml", ".csv"}

print("=" * 65)
print("SEARCHING FOR GCN TRAINING LABEL MAPPING")
print("=" * 65)

matches = 0

for path in ROOT.rglob("*"):

    if not path.is_file():
        continue

    if any(part in SKIP_DIRS for part in path.parts):
        continue

    if path.suffix.lower() not in EXTENSIONS:
        continue

    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()
    except Exception:
        continue

    found = []

    for line_number, line in enumerate(lines, start=1):
        if any(term.lower() in line.lower() for term in SEARCH_TERMS):
            found.append((line_number, line.strip()))

    if found:
        matches += 1
        print(f"\nFILE: {path}")

        for line_number, line in found[:20]:
            print(f"  Line {line_number}: {line[:250]}")

print("\n" + "=" * 65)
print("Files containing matching terms:", matches)
print("=" * 65)
