from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = ROOT_DIR / "models" / "gcn_mfcad.pt"

OUTPUT_3D = ROOT_DIR / "outputs" / "3d"

DEVICE = "cpu"