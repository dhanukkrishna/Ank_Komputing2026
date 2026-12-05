
# Project_PMI/main.py

import json
from pathlib import Path
from datetime import datetime

# PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parent

# Input files
DRAWING_2D = (
    PROJECT_ROOT
    / "datasets"
    / "drawings_2d"
    / "drawing.png"
)

MODEL_3D = (
    PROJECT_ROOT
    / "datasets"
    / "models_3d"
    / "model.STEP"
)

# Trained GCN checkpoint
GCN_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "gcn_mfcad.pt"
)

# Output directories
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
OUTPUT_2D = OUTPUT_ROOT / "2d"
OUTPUT_3D = OUTPUT_ROOT / "3d"

# Execution settings
RUN_2D = True
RUN_3D = True

DEVICE = "cpu"


# IMPORT RECOGNITION MODULES

from src.recognition_2d.recognize_2d import run_2d_recognition
from src.recognition_3d.recognize_3d import Recognize3D


#  MAIN PIPELINE

def main():

    print("\n" + "=" * 60)
    print("       2D-3D CAD FEATURE RECOGNITION PIPELINE")
    print("=" * 60)

    if not RUN_2D and not RUN_3D:
        raise ValueError("Both RUN_2D and RUN_3D are disabled.")

    OUTPUT_2D.mkdir(parents=True, exist_ok=True)
    OUTPUT_3D.mkdir(parents=True, exist_ok=True)

    summary = {
        "project": "Project_PMI",
        "timestamp": datetime.now().isoformat(),
        "inputs": {},
        "execution": {}
    }

    # 2D RECOGNITION USING QWEN VISION
    
    if RUN_2D:

        print("\n" + "-" * 50)
        print("STARTING 2D RECOGNITION")
        print("-" * 50)

        try:

            if not DRAWING_2D.is_file():
                raise FileNotFoundError(
                    f"2D drawing not found: {DRAWING_2D}"
                )

            summary["inputs"]["2d"] = str(DRAWING_2D)

            results_2d = run_2d_recognition(DRAWING_2D)

            successful = sum(
                page.get("status") == "success"
                for page in results_2d
            )

            summary["execution"]["2d"] = {
                "status": (
                    "success"
                    if successful == len(results_2d)
                    else "completed_with_errors"
                ),
                "total_pages": len(results_2d),
                "successful_pages": successful,
                "output": str(
                    OUTPUT_2D / "2d_recognition.json"
                )
            }

        except Exception as error:

            print("\n2D recognition failed:", error)

            summary["execution"]["2d"] = {
                "status": "failed",
                "error": str(error)
            }

    
    #  3D RECOGNITION USING TRAINED GCN
    
    if RUN_3D:

        print("\n" + "-" * 50)
        print("STARTING 3D RECOGNITION")
        print("-" * 50)

        try:

            if not MODEL_3D.is_file():
                raise FileNotFoundError(
                    f"3D STEP file not found: {MODEL_3D}"
                )

            if not GCN_CHECKPOINT.is_file():
                raise FileNotFoundError(
                    f"GCN checkpoint not found: {GCN_CHECKPOINT}"
                )

            summary["inputs"]["3d"] = str(MODEL_3D)
            summary["inputs"]["gcn_checkpoint"] = str(
                GCN_CHECKPOINT
            )

            recognizer = Recognize3D(
                step_path=MODEL_3D,
                checkpoint_path=GCN_CHECKPOINT,
                output_dir=OUTPUT_3D,
                device=DEVICE
            )

            results_3d = recognizer.run()

            summary["execution"]["3d"] = {
                "status": "success",
                "total_faces": results_3d["statistics"]["total_faces"],
                "recognized_faces": results_3d["statistics"]["recognized_faces"],
                "output": str(
                    OUTPUT_3D / "3d_recognition.json"
                )
            }

        except Exception as error:

            print("\n3D recognition failed:", error)

            summary["execution"]["3d"] = {
                "status": "failed",
                "error": str(error)
            }

    #  SAVE PIPELINE SUMMARY
    
    summary_path = OUTPUT_ROOT / "pipeline_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    #  FINAL STATUS
    
    # print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    # print("=" * 60)

    for stage, result in summary["execution"].items():
        print(f"{stage.upper()}: {result['status']}")

    print("\nPipeline summary:", summary_path)
    print("\nExecution finished.")


# ENTRY POINT

if __name__ == "__main__":
    main()
