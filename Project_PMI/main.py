
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent

DRAWING_2D = PROJECT_ROOT / "datasets" / "drawings_2d" / "drawing.png"
MODEL_3D = PROJECT_ROOT / "datasets" / "models_3d" / "model.STEP"
GCN_CHECKPOINT = PROJECT_ROOT / "models" / "gcn_mfcad.pt"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"
OUTPUT_2D = OUTPUT_ROOT / "2d"
OUTPUT_3D = OUTPUT_ROOT / "3d"
OUTPUT_UNIFIED = OUTPUT_ROOT / "unified"

DEVICE = "cpu"


def require_file(path, description):
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def require_output(path, description):
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} was not generated: {path}"
        )


def main():
    print("=" * 65)
    print("2D-3D CAD PMI INTEGRATION PIPELINE")
    print("=" * 65)

    # Validate inputs before starting.
    require_file(DRAWING_2D, "2D drawing")
    require_file(MODEL_3D, "3D STEP model")
    require_file(GCN_CHECKPOINT, "GCN checkpoint")

    for folder in (OUTPUT_2D, OUTPUT_3D, OUTPUT_UNIFIED):
        folder.mkdir(parents=True, exist_ok=True)

    summary = {
        "project": "Project_PMI",
        "started_at": datetime.now().isoformat(),
        "inputs": {
            "drawing": str(DRAWING_2D),
            "step": str(MODEL_3D),
            "gcn_checkpoint": str(GCN_CHECKPOINT),
        },
        "stages": {}
    }

    try:
        # -------------------------------------------------
        # 1. 2D DRAWING RECOGNITION
        # -------------------------------------------------
        print("\n[1/8] 2D DRAWING RECOGNITION")

        from src.recognition_2d.recognize_2d import run_2d_recognition

        results_2d = run_2d_recognition(DRAWING_2D)

        if not results_2d or any(
            page.get("status") != "success"
            for page in results_2d
        ):
            raise RuntimeError(
                "2D recognition did not successfully process every page."
            )

        drawing_json = OUTPUT_2D / "2d_recognition.json"
        require_output(drawing_json, "2D recognition JSON")

        summary["stages"]["2d_recognition"] = "success"

        # -------------------------------------------------
        # 2. 3D GCN RECOGNITION
        # -------------------------------------------------
        print("\n[2/8] 3D GCN RECOGNITION")

        from src.recognition_3d.recognize_3d import Recognize3D

        recognizer = Recognize3D(
            step_path=MODEL_3D,
            checkpoint_path=GCN_CHECKPOINT,
            output_dir=OUTPUT_3D,
            device=DEVICE
        )

        results_3d = recognizer.run()

        recognition_json = OUTPUT_3D / "3d_recognition.json"
        graph_json = OUTPUT_3D / "feature_graph.json"

        require_output(recognition_json, "3D recognition JSON")
        require_output(graph_json, "3D feature graph")

        summary["stages"]["3d_recognition"] = {
            "status": "success",
            "total_faces": results_3d["statistics"]["total_faces"]
        }

        # -------------------------------------------------
        # 3. ANALYTIC GEOMETRY EXTRACTION
        # -------------------------------------------------
        print("\n[3/8] ANALYTIC GEOMETRY EXTRACTION")

        from inspect_step_analytic_geometry import extract_analytic_geometry

        geometry_json = OUTPUT_3D / "analytic_geometry.json"

        geometry = extract_analytic_geometry(
            MODEL_3D,
            geometry_json
        )

        if not geometry:
            raise RuntimeError("No analytic geometry faces were extracted.")

        summary["stages"]["analytic_geometry"] = {
            "status": "success",
            "total_faces": len(geometry)
        }

        # -------------------------------------------------
        # 4. DIAMETER CORRESPONDENCE
        # -------------------------------------------------
        print("\n[4/8] DIAMETER CORRESPONDENCE")

        from src.recognition_3d.correspondence_engine import (
            main as run_diameter_correspondence
        )

        run_diameter_correspondence()

        diameter_json = (
            OUTPUT_UNIFIED / "correspondence_candidates.json"
        )
        require_output(diameter_json, "Diameter correspondence")

        summary["stages"]["diameter_correspondence"] = "success"

        # -------------------------------------------------
        # 5. RADIUS CORRESPONDENCE
        # -------------------------------------------------
        print("\n[5/8] RADIUS CORRESPONDENCE")

        from src.integration.radius_correspondence import (
            main as run_radius_correspondence
        )

        run_radius_correspondence()

        radius_json = (
            OUTPUT_UNIFIED / "radius_correspondence_candidates.json"
        )
        require_output(radius_json, "Radius correspondence")

        summary["stages"]["radius_correspondence"] = "success"

        # -------------------------------------------------
        # 6. UNIFIED PMI INTEGRATION
        # -------------------------------------------------
        print("\n[6/8] UNIFIED PMI INTEGRATION")

        from src.integration.unified_pmi import (
            main as run_unified_pmi
        )

        run_unified_pmi()

        unified_json = OUTPUT_UNIFIED / "unified_pmi.json"
        require_output(unified_json, "Unified PMI JSON")

        summary["stages"]["unified_pmi"] = "success"

        # -------------------------------------------------
        # 7. 3D MODEL EXPORT
        # -------------------------------------------------
        print("\n[7/8] 3D MODEL EXPORT")

        from src.visualization.export_moddel import (
            main as export_3d_model
        )

        export_3d_model()

        glb_file = (
            PROJECT_ROOT / "outputs" / "visualization" / "model.glb"
        )
        metadata_file = (
            PROJECT_ROOT / "outputs" / "visualization" /
            "face_metadata.json"
        )

        require_output(glb_file, "3D GLB model")
        require_output(metadata_file, "3D face metadata")

        summary["stages"]["3d_export"] = "success"

        # -------------------------------------------------
        # 8. FINAL SUMMARY
        # -------------------------------------------------
        summary["stages"]["pipeline"] = "success"

    except Exception as error:
        summary["stages"]["pipeline"] = "failed"
        summary["error"] = str(error)

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

        with open(
            OUTPUT_ROOT / "pipeline_summary.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4, ensure_ascii=False)

        print("\nPIPELINE STOPPED")
        print("Reason:", error)
        raise

    summary["finished_at"] = datetime.now().isoformat()

    with open(
        OUTPUT_ROOT / "pipeline_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("ALL PIPELINE STAGES COMPLETED")
    print("=" * 65)

    print("\nMain research output:")
    print(OUTPUT_UNIFIED / "unified_pmi.json")

    print("\nVisualization output:")
    print(PROJECT_ROOT / "visualization" / "index.html")

    print("\nPipeline summary:")
    print(OUTPUT_ROOT / "pipeline_summary.json")


if __name__ == "__main__":
    main()
