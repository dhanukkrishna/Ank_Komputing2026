import json
from pathlib import Path

from .step_processor import load_step


def run_3d_recognition(step_path):

    step_path = Path(step_path)

    if not step_path.exists():
        raise FileNotFoundError(step_path)

    shape = load_step(step_path)

    # Next stages will be connected to your existing implementation:
    #
    # 1. Extract B-Rep face features
    # 2. Build graph
    # 3. Load trained GNN
    # 4. Predict face classes
    # 5. Group faces into machining features
    # 6. Calculate feature geometry

    result = {
        "model_id": step_path.stem,
        "source_file": step_path.name,
        "status": "step_loaded",
        "features": [],
        "message": "STEP loaded. GNN inference adapter pending integration."
    }

    output_dir = Path("outputs/3d")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{step_path.stem}_3d.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    return result