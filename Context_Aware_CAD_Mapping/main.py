"""
End-to-end Context-Aware CAD Mapping pipeline.

Run from the project root:
    python main.py

The pipeline regenerates every intermediate output in dependency order.
It does not reuse existing mapping JSON files as inputs.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from src.input_loader import load_drawing, load_step
from src.recognition_2d.drawing_analyzer import analyze_drawing
from src.recognition_3d.step_processor import analyze_step
from src.recognition_3d.geometry_extractor import recognize_features
from src.recognition_3d.semantic_feature_recognizer import (
    recognize_semantic_features,
)
from src.recognition_3d.slot_recognizer import recognize_slot_candidates

from src.mapping.feature_normalizer import normalize_features
from src.mapping.candidate_generator import run_candidate_generation
from src.mapping.context_reasoner import run_context_reasoning
from src.mapping.correspondence import run_correspondence, build_summary as build_correspondence_summary
from src.mapping.confidence import (
    run_confidence_assessment,
    build_summary as build_confidence_summary,
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DRAWING_PATH = PROJECT_ROOT / "datasets" / "drawings_2d" / "drawing.png"
STEP_PATH = PROJECT_ROOT / "datasets" / "models_3d" / "model.STEP"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_2D_DIR = OUTPUT_DIR / "2d"
OUTPUT_3D_DIR = OUTPUT_DIR / "3d"
OUTPUT_MAPPING_DIR = OUTPUT_DIR / "mapping"

OUTPUT_2D = OUTPUT_2D_DIR / "2d_annotations.json"
OUTPUT_3D = OUTPUT_3D_DIR / "3d_geometry.json"
OUTPUT_GEOMETRIC = OUTPUT_3D_DIR / "manufacturing_features.json"
OUTPUT_SEMANTIC = OUTPUT_3D_DIR / "semantic_features.json"
OUTPUT_SLOTS = OUTPUT_3D_DIR / "slot_candidates.json"

OUTPUT_NORMALIZED = OUTPUT_MAPPING_DIR / "normalized_features.json"
OUTPUT_CANDIDATES = OUTPUT_MAPPING_DIR / "candidate_correspondences.json"
OUTPUT_CONTEXT = OUTPUT_MAPPING_DIR / "context_reasoning.json"
OUTPUT_FINAL = OUTPUT_MAPPING_DIR / "final_correspondence.json"
OUTPUT_CONFIDENCE = OUTPUT_MAPPING_DIR / "confidence_assessment.json"


def save_json(data: dict, path: Path) -> None:
    """Write JSON safely and consistently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False, allow_nan=False)


def validate_inputs() -> None:
    """Fail early with clear messages when an input is missing."""
    missing = [path for path in (DRAWING_PATH, STEP_PATH) if not path.is_file()]
    if missing:
        details = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Required input file(s) not found:\n"
            f"{details}\n\n"
            "Expected project layout:\n"
            "  datasets/drawings_2d/drawing.png\n"
            "  datasets/models_3d/model.STEP"
        )

    for folder in (OUTPUT_2D_DIR, OUTPUT_3D_DIR, OUTPUT_MAPPING_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def print_stage(number: int, total: int, title: str) -> None:
    print("\n" + "=" * 76)
    print(f"[{number:02d}/{total:02d}] {title}")
    print("=" * 76)


def run_pipeline() -> dict:
    started = datetime.now(timezone.utc).isoformat()

    print("\nCONTEXT-AWARE CAD MAPPING — FULL PIPELINE")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Drawing      : {DRAWING_PATH}")
    print(f"STEP model   : {STEP_PATH}")

    validate_inputs()

    # 1. Input checks / STEP loading
    print_stage(1, 11, "INPUT LOADING AND VALIDATION")
    drawing_info = load_drawing(DRAWING_PATH)
    step_shape, step_info = load_step(STEP_PATH)

    # 2. 2D drawing annotation extraction (Qwen Vision API)
    print_stage(2, 11, "2D DRAWING ANNOTATION EXTRACTION")
    drawing_data = analyze_drawing(DRAWING_PATH, OUTPUT_2D)

    # 3. STEP B-Rep extraction
    print_stage(3, 11, "3D STEP B-REP / TOPOLOGY EXTRACTION")
    geometry_data = analyze_step(step_shape, STEP_PATH, OUTPUT_3D)

    # 4. Geometric cylindrical candidates
    print_stage(4, 11, "GEOMETRIC FEATURE CANDIDATE EXTRACTION")
    geometric_candidates = recognize_features(geometry_data, OUTPUT_GEOMETRIC)

    # 5. Semantic cylindrical feature recognition
    print_stage(5, 11, "SEMANTIC 3D FEATURE RECOGNITION")
    semantic_data = recognize_semantic_features(geometry_data, OUTPUT_SEMANTIC)

    # 6. Slot / groove candidate recognition
    print_stage(6, 11, "SLOT / GROOVE CANDIDATE RECOGNITION")
    slot_data = recognize_slot_candidates(geometry_data, OUTPUT_SLOTS)

    # 7. Normalize 2D and 3D recognition outputs
    print_stage(7, 11, "COMMON FEATURE NORMALIZATION")
    normalized_data = normalize_features(
        OUTPUT_2D,
        OUTPUT_SEMANTIC,
        OUTPUT_SLOTS,
        OUTPUT_NORMALIZED,
    )

    # 8. Generate 2D–3D candidate pairs
    print_stage(8, 11, "2D–3D CANDIDATE GENERATION")
    candidate_data = run_candidate_generation(
        OUTPUT_NORMALIZED,
        OUTPUT_CANDIDATES,
    )

    # 9. Evaluate topology, semantics, spatial and group context
    print_stage(9, 11, "CONTEXT / TOPOLOGY / SPATIAL REASONING")
    context_results = run_context_reasoning(
        normalized_data,
        candidate_data,
        geometry_data,
    )
    context_data = {
        "project": "Context_Aware_CAD_Mapping",
        "module": "context_reasoner",
        "status": "completed",
        "method": "geometry_topology_and_semantic_context",
        **context_results,
    }
    save_json(context_data, OUTPUT_CONTEXT)

    # 10. Rank and preserve candidate correspondences
    print_stage(10, 11, "FINAL CORRESPONDENCE DECISION")
    final_features = run_correspondence(context_data)
    correspondence_summary = build_correspondence_summary(final_features)
    final_data = {
        "project": "Context-Aware CAD Mapping",
        "module": "Final Correspondence Engine",
        "status": "completed",
        "method": "Context-aware candidate ranking with ambiguity and group preservation.",
        "score_interpretation": (
            "All scores are heuristic support scores, not calibrated probabilities."
        ),
        "unit_status": (
            "STEP units remain unverified. Dimensional comparison is not performed."
        ),
        "summary": correspondence_summary,
        "spatial_groups": context_data.get("spatial_groups", {}),
        "correspondences": final_features,
        "method_notes": [
            "All candidate alternatives are preserved.",
            "Supported groups require quantity and spatial symmetry agreement.",
            "A leading candidate is not a confirmed match.",
            "Ambiguous candidates are not arbitrarily selected.",
            "Multiple 2D annotations may reference overlapping 3D geometry.",
            "No dimensional comparison is performed while STEP units remain unverified.",
        ],
    }
    save_json(final_data, OUTPUT_FINAL)

    # 11. Separate evidence / identifiability / recognition assessment
    print_stage(11, 11, "CONFIDENCE / EVIDENCE ASSESSMENT")
    assessments = run_confidence_assessment(final_data, normalized_data)
    confidence_summary = build_confidence_summary(assessments)
    confidence_data = {
        "project": "Context-Aware CAD Mapping",
        "module": "Confidence Assessment",
        "status": "completed",
        "method": (
            "Separate assessment of candidate evidence strength, "
            "mapping identifiability, and recognition reliability."
        ),
        "interpretation": (
            "All assessment indices are heuristic. They are not calibrated "
            "probabilities or statistical confidence intervals."
        ),
        "unit_status": normalized_data.get("unit_compatibility", {}),
        "summary": confidence_summary,
        "assessments": assessments,
        "method_notes": [
            "Strong candidate evidence does not guarantee a unique mapping.",
            "Mapping identifiability is assessed separately from evidence strength.",
            "Original 2D and 3D recognition scores are preserved separately.",
            "No dimensional evidence is assumed while STEP units are unverified.",
            "No correspondence is promoted to confirmed by this module.",
        ],
    }
    save_json(confidence_data, OUTPUT_CONFIDENCE)

    finished = datetime.now(timezone.utc).isoformat()

    manifest = {
        "project": "Context_Aware_CAD_Mapping",
        "pipeline_status": "completed",
        "started_at_utc": started,
        "finished_at_utc": finished,
        "inputs": {
            "drawing": str(DRAWING_PATH.relative_to(PROJECT_ROOT)),
            "step": str(STEP_PATH.relative_to(PROJECT_ROOT)),
        },
        "counts": {
            "drawing_annotations": len(drawing_data.get("geometric_features", [])),
            "drawing_dimensions": len(drawing_data.get("dimensions", [])),
            "brep_faces": len(geometry_data.get("faces", [])),
            "brep_edges": len(geometry_data.get("edges", [])),
            "geometric_candidates": len(geometric_data.get("faces", [])) and len(geometric_data.get("faces", [])),
            "semantic_candidates": len(semantic_data.get("features", [])),
            "slot_candidates": len(slot_data.get("features", [])),
            "normalized_2d_features": len(normalized_data["drawing_2d"]["features"]),
            "normalized_3d_features": len(normalized_data["model_3d"]["features"]),
            "candidate_pairs": len(candidate_data.get("candidate_pairs", [])),
            "final_correspondences": len(final_data.get("correspondences", [])),
            "confidence_assessments": len(assessments),
        },
        "unit_compatibility": normalized_data.get("unit_compatibility", {}),
        "outputs": {
            "2d_annotations": str(OUTPUT_2D.relative_to(PROJECT_ROOT)),
            "3d_geometry": str(OUTPUT_3D.relative_to(PROJECT_ROOT)),
            "geometric_features": str(OUTPUT_GEOMETRIC.relative_to(PROJECT_ROOT)),
            "semantic_features": str(OUTPUT_SEMANTIC.relative_to(PROJECT_ROOT)),
            "slot_candidates": str(OUTPUT_SLOTS.relative_to(PROJECT_ROOT)),
            "normalized_features": str(OUTPUT_NORMALIZED.relative_to(PROJECT_ROOT)),
            "candidate_correspondences": str(OUTPUT_CANDIDATES.relative_to(PROJECT_ROOT)),
            "context_reasoning": str(OUTPUT_CONTEXT.relative_to(PROJECT_ROOT)),
            "final_correspondence": str(OUTPUT_FINAL.relative_to(PROJECT_ROOT)),
            "confidence_assessment": str(OUTPUT_CONFIDENCE.relative_to(PROJECT_ROOT)),
        },
    }
    save_json(manifest, OUTPUT_DIR / "pipeline_report.json")

    print("\n" + "=" * 76)
    print("FULL PIPELINE COMPLETED")
    print("=" * 76)
    print(f"2D geometric annotations : {manifest['counts']['drawing_annotations']}")
    print(f"2D dimensions             : {manifest['counts']['drawing_dimensions']}")
    print(f"3D B-Rep faces            : {manifest['counts']['brep_faces']}")
    print(f"3D B-Rep edges            : {manifest['counts']['brep_edges']}")
    print(f"Semantic candidates       : {manifest['counts']['semantic_candidates']}")
    print(f"Slot candidates           : {manifest['counts']['slot_candidates']}")
    print(f"2D–3D candidate pairs     : {manifest['counts']['candidate_pairs']}")
    print(f"Final correspondence rows : {manifest['counts']['final_correspondences']}")
    print(f"Confidence assessments    : {manifest['counts']['confidence_assessments']}")
    print("\nIMPORTANT: all scores are heuristic; candidates are not guaranteed matches.")
    print("STEP units remain unverified; dimensional comparison stays disabled.")
    print(f"\nPipeline report: {OUTPUT_DIR / 'pipeline_report.json'}")

    return manifest


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print("\nPIPELINE FAILED")
        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)
