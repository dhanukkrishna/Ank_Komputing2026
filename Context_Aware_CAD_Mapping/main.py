
"""
Context-Aware CAD Mapping
Interactive 3D STEP PMI Viewer

Single entry point:
    python main.py

Pipeline:
    1. Input loading
    2. 2D drawing annotation extraction
    3. STEP B-Rep geometry extraction
    4. Geometric feature recognition
    5. Semantic feature recognition
    6. Slot and groove recognition
    7. STEP face mesh generation
    8. 2D/3D feature normalization
    9. Candidate correspondence generation
    10. Context-aware reasoning
    11. Final correspondence
    12. Confidence and ambiguity assessment
    13. Interactive viewer data validation

The pipeline then starts the PMI review server.

AP242 export is intentionally excluded.
"""

import json
import sys

from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DRAWING_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "drawings_2d"
    / "drawing.png"
)

STEP_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "models_3d"
    / "model.STEP"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_2D = OUTPUT_DIR / "2d" / "2d_annotations.json"

OUTPUT_3D = OUTPUT_DIR / "3d" / "3d_geometry.json"

OUTPUT_GEOMETRIC_CANDIDATES = (
    OUTPUT_DIR / "3d" / "manufacturing_features.json"
)

OUTPUT_SEMANTIC_FEATURES = (
    OUTPUT_DIR / "3d" / "semantic_features.json"
)

OUTPUT_SLOT_CANDIDATES = (
    OUTPUT_DIR / "3d" / "slot_candidates.json"
)

OUTPUT_FACE_MESH = (
    OUTPUT_DIR / "3d" / "face_mesh.json"
)

OUTPUT_NORMALIZED = (
    OUTPUT_DIR / "mapping" / "normalized_features.json"
)

OUTPUT_CANDIDATES = (
    OUTPUT_DIR / "mapping" / "candidate_correspondences.json"
)

OUTPUT_CONTEXT = (
    OUTPUT_DIR / "mapping" / "context_reasoning.json"
)

OUTPUT_CORRESPONDENCE = (
    OUTPUT_DIR / "mapping" / "final_correspondence.json"
)

OUTPUT_CONFIDENCE = (
    OUTPUT_DIR / "mapping" / "confidence_assessment.json"
)

OUTPUT_PIPELINE_REPORT = (
    OUTPUT_DIR / "pipeline_report.json"
)


# ============================================================
# PROJECT MODULES
# ============================================================

from src.input_loader import load_drawing, load_step

from src.recognition_2d.drawing_analyzer import analyze_drawing

from src.recognition_3d.step_processor import analyze_step

from src.recognition_3d.geometry_extractor import recognize_features

from src.recognition_3d.semantic_feature_recognizer import (
    recognize_semantic_features
)

from src.recognition_3d.slot_recognizer import (
    recognize_slot_candidates
)

from src.mapping.feature_normalizer import normalize_features

from src.mapping.candidate_generator import (
    run_candidate_generation
)

from src.mapping.context_reasoner import (
    run_context_reasoning
)

from src.mapping.correspondence import (
    run_correspondence,
    build_summary as build_correspondence_summary
)

from src.mapping.confidence import (
    run_confidence_assessment,
    build_summary as build_confidence_summary
)

from visualization.export_step_mesh import export_face_meshes

from src.mapping.pmi_review_server import PMIReviewServer


# ============================================================
# PIPELINE STATUS
# ============================================================

PIPELINE_STATUS = {}


def log_stage(number, title):
    print("\n" + "=" * 70)
    print(f"[STAGE {number}] {title}")
    print("=" * 70)


def mark_stage(name, status, output=None, details=None):
    PIPELINE_STATUS[name] = {
        "status": status,
        "output": str(output) if output else None,
        "details": details or {}
    }


def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_inputs():

    if not DRAWING_PATH.exists():
        raise FileNotFoundError(
            f"Drawing file not found: {DRAWING_PATH}"
        )

    if not STEP_PATH.exists():
        raise FileNotFoundError(
            f"STEP file not found: {STEP_PATH}"
        )

    if STEP_PATH.suffix.lower() not in {".step", ".stp"}:
        raise ValueError(
            "The 3D model must be a STEP or STP file."
        )

    if DRAWING_PATH.suffix.lower() not in {
        ".png", ".jpg", ".jpeg"
    }:
        raise ValueError(
            "The engineering drawing must be PNG, JPG or JPEG."
        )

    print("Drawing:", DRAWING_PATH)
    print("STEP model:", STEP_PATH)


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_viewer_pipeline():

    global PIPELINE_STATUS
    PIPELINE_STATUS = {}

    print("\nCONTEXT-AWARE CAD MAPPING PIPELINE")
    print("Interactive 3D STEP PMI Viewer")

    validate_inputs()

    # --------------------------------------------------------
    # STAGE 1 — INPUT LOADING
    # --------------------------------------------------------

    log_stage(1, "INPUT LOADING")

    drawing_info = load_drawing(DRAWING_PATH)

    step_shape, step_info = load_step(STEP_PATH)

    if step_shape is None or step_shape.IsNull():
        raise RuntimeError(
            "The STEP loader returned an empty or null shape."
        )

    mark_stage(
        "input_loading",
        "completed",
        details={
            "drawing": drawing_info,
            "step": step_info
        }
    )

    # --------------------------------------------------------
    # STAGE 2 — 2D DRAWING ANNOTATION EXTRACTION
    # --------------------------------------------------------

    log_stage(2, "2D DRAWING ANNOTATION EXTRACTION")

    drawing_annotations = analyze_drawing(
        DRAWING_PATH,
        OUTPUT_2D
    )

    mark_stage(
        "drawing_annotation_extraction",
        "completed",
        OUTPUT_2D,
        {
            "geometric_features": len(
                drawing_annotations.get("geometric_features", [])
            ),
            "dimensions": len(
                drawing_annotations.get("dimensions", [])
            ),
            "gdt_annotations": len(
                drawing_annotations.get("gdt_annotations", [])
            ),
            "text_annotations": len(
                drawing_annotations.get("text_annotations", [])
            )
        }
    )

    # --------------------------------------------------------
    # STAGE 3 — STEP B-REP GEOMETRY EXTRACTION
    # --------------------------------------------------------

    log_stage(3, "STEP B-REP GEOMETRY EXTRACTION")

    geometry_data = analyze_step(
        step_shape,
        STEP_PATH,
        OUTPUT_3D
    )

    mark_stage(
        "step_geometry_extraction",
        "completed",
        OUTPUT_3D,
        geometry_data.get("model_metadata", {})
    )

    # --------------------------------------------------------
    # STAGE 4 — GEOMETRIC FEATURE RECOGNITION
    # --------------------------------------------------------

    log_stage(4, "GEOMETRIC FEATURE EXTRACTION")

    geometric_candidates = recognize_features(
        geometry_data,
        OUTPUT_GEOMETRIC_CANDIDATES
    )

    mark_stage(
        "geometric_feature_recognition",
        "completed",
        OUTPUT_GEOMETRIC_CANDIDATES,
        geometric_candidates.get("summary", {})
    )

    # --------------------------------------------------------
    # STAGE 5 — SEMANTIC FEATURE RECOGNITION
    # --------------------------------------------------------

    log_stage(5, "SEMANTIC 3D FEATURE RECOGNITION")

    semantic_features = recognize_semantic_features(
        geometry_data,
        OUTPUT_SEMANTIC_FEATURES
    )

    mark_stage(
        "semantic_feature_recognition",
        "completed",
        OUTPUT_SEMANTIC_FEATURES,
        {
            "feature_count": len(
                semantic_features.get("features", [])
            )
        }
    )

    # --------------------------------------------------------
    # STAGE 6 — SLOT AND GROOVE RECOGNITION
    # --------------------------------------------------------

    log_stage(6, "SLOT AND GROOVE RECOGNITION")

    slot_results = recognize_slot_candidates(
        geometry_data,
        OUTPUT_SLOT_CANDIDATES
    )

    mark_stage(
        "slot_recognition",
        "completed",
        OUTPUT_SLOT_CANDIDATES,
        slot_results.get("summary", {})
    )

    # --------------------------------------------------------
    # STAGE 7 — STEP FACE MESH GENERATION
    # --------------------------------------------------------

    log_stage(7, "3D STEP FACE MESH GENERATION")

    face_meshes = export_face_meshes(step_shape)

    geometry_face_ids = [
        int(face["face_id"])
        for face in geometry_data.get("faces", [])
    ]

    mesh_face_ids = [
        int(face["face_id"])
        for face in face_meshes
    ]

    if geometry_face_ids != mesh_face_ids:
        raise RuntimeError(
            "Face ID mismatch between STEP geometry and face mesh.\n"
            f"Geometry face IDs: {geometry_face_ids}\n"
            f"Mesh face IDs: {mesh_face_ids}"
        )

    mesh_output = {
        "schema_version": "1.0",
        "source_file": STEP_PATH.name,
        "face_count": len(face_meshes),
        "face_id_validation": "passed",
        "faces": face_meshes
    }

    save_json(mesh_output, OUTPUT_FACE_MESH)

    mark_stage(
        "face_mesh_generation",
        "completed",
        OUTPUT_FACE_MESH,
        {
            "face_count": len(face_meshes),
            "face_id_validation": "passed"
        }
    )

    # --------------------------------------------------------
    # STAGE 8 — 2D / 3D FEATURE NORMALIZATION
    # --------------------------------------------------------

    log_stage(8, "2D / 3D FEATURE NORMALIZATION")

    normalized_data = normalize_features(
        drawing_path=OUTPUT_2D,
        semantic_path=OUTPUT_SEMANTIC_FEATURES,
        slot_path=OUTPUT_SLOT_CANDIDATES,
        output_path=OUTPUT_NORMALIZED
    )

    mark_stage(
        "feature_normalization",
        "completed",
        OUTPUT_NORMALIZED,
        normalized_data.get("unit_compatibility", {})
    )

    # --------------------------------------------------------
    # STAGE 9 — CANDIDATE CORRESPONDENCE GENERATION
    # --------------------------------------------------------

    log_stage(9, "2D-3D CANDIDATE CORRESPONDENCE")

    candidate_data = run_candidate_generation(
        input_path=OUTPUT_NORMALIZED,
        output_path=OUTPUT_CANDIDATES
    )

    mark_stage(
        "candidate_generation",
        "completed",
        OUTPUT_CANDIDATES,
        {
            "total_2d_features": candidate_data.get(
                "total_2d_features", 0
            ),
            "total_3d_features": candidate_data.get(
                "total_3d_features", 0
            ),
            "total_candidate_pairs": candidate_data.get(
                "total_candidate_pairs", 0
            )
        }
    )

    # --------------------------------------------------------
    # STAGE 10 — CONTEXT-AWARE REASONING
    # --------------------------------------------------------

    log_stage(10, "CONTEXT-AWARE CORRESPONDENCE REASONING")

    context_results = run_context_reasoning(
        normalized_data,
        candidate_data,
        geometry_data
    )

    context_output = {
        "project": "Context_Aware_CAD_Mapping",
        "module": "context_reasoner",
        "status": "completed",
        "method": "geometry_topology_and_semantic_context",
        **context_results
    }

    save_json(context_output, OUTPUT_CONTEXT)

    mark_stage(
        "context_reasoning",
        "completed",
        OUTPUT_CONTEXT,
        {
            "evaluated_candidate_pairs": context_results.get(
                "total_candidate_pairs_evaluated", 0
            ),
            "spatial_groups": len(
                context_results.get("spatial_groups", {})
            )
        }
    )

    # --------------------------------------------------------
    # STAGE 11 — FINAL DRAWING-TO-3D CORRESPONDENCE
    # --------------------------------------------------------

    log_stage(11, "FINAL DRAWING-TO-3D CORRESPONDENCE")

    final_features = run_correspondence(context_output)

    correspondence_summary = build_correspondence_summary(
        final_features
    )

    correspondence_output = {
        "project": "Context-Aware CAD Mapping",
        "module": "Final Correspondence Engine",
        "status": "completed",
        "method": (
            "Context-aware candidate ranking with "
            "ambiguity and group preservation."
        ),
        "score_interpretation": (
            "Scores are heuristic support scores, "
            "not calibrated probabilities."
        ),
        "unit_status": (
            "STEP units must be verified before "
            "dimensional comparison."
        ),
        "summary": correspondence_summary,
        "spatial_groups": context_output.get(
            "spatial_groups", {}
        ),
        "correspondences": final_features,
        "method_notes": [
            "Candidate alternatives are preserved.",
            "A leading candidate is not a confirmed match.",
            "Ambiguous mappings are not arbitrarily selected.",
            "Heuristic scores are not probabilities.",
            "Dimensions and GD&T require annotation-level mapping."
        ]
    }

    save_json(
        correspondence_output,
        OUTPUT_CORRESPONDENCE
    )

    mark_stage(
        "final_correspondence",
        "completed",
        OUTPUT_CORRESPONDENCE,
        correspondence_summary
    )

    # --------------------------------------------------------
    # STAGE 12 — CONFIDENCE AND AMBIGUITY ASSESSMENT
    # --------------------------------------------------------

    log_stage(12, "CONFIDENCE AND AMBIGUITY ASSESSMENT")

    confidence_features = run_confidence_assessment(
        correspondence_output,
        normalized_data
    )

    confidence_summary = build_confidence_summary(
        confidence_features
    )

    confidence_output = {
        "project": "Context-Aware CAD Mapping",
        "module": "Confidence Assessment",
        "status": "completed",
        "method": (
            "Separate assessment of evidence strength, "
            "mapping identifiability, and recognition reliability."
        ),
        "interpretation": (
            "Assessment indices are heuristic and are not "
            "calibrated probabilities."
        ),
        "unit_status": normalized_data.get(
            "unit_compatibility", {}
        ),
        "summary": confidence_summary,
        "assessments": confidence_features,
        "method_notes": [
            "Evidence strength and mapping identifiability are separate.",
            "A strong candidate may still be ambiguous.",
            "Original recognition scores are retained separately.",
            "No mapping is automatically promoted to confirmed."
        ]
    }

    save_json(
        confidence_output,
        OUTPUT_CONFIDENCE
    )

    mark_stage(
        "confidence_assessment",
        "completed",
        OUTPUT_CONFIDENCE,
        confidence_summary
    )

    # --------------------------------------------------------
    # STAGE 13 — VIEWER DATA VALIDATION
    # --------------------------------------------------------

    log_stage(13, "INTERACTIVE VIEWER DATA VALIDATION")

    required_files = [
        OUTPUT_2D,
        OUTPUT_3D,
        OUTPUT_FACE_MESH,
        OUTPUT_NORMALIZED,
        OUTPUT_CANDIDATES,
        OUTPUT_CONTEXT,
        OUTPUT_CORRESPONDENCE,
        OUTPUT_CONFIDENCE
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise RuntimeError(
            "Required viewer files are missing:\n"
            + "\n".join(missing_files)
        )

    viewer_report = {
        "viewer": "Interactive 3D STEP PMI Viewer",
        "status": "data_ready",
        "viewer_entry": str(
            PROJECT_ROOT / "visualization" / "index.html"
        ),
        "required_data": [
            str(path.relative_to(PROJECT_ROOT))
            for path in required_files
        ],
        "mesh_face_count": len(face_meshes),
        "annotation_count": sum([
            len(drawing_annotations.get("geometric_features", [])),
            len(drawing_annotations.get("dimensions", [])),
            len(drawing_annotations.get("gdt_annotations", [])),
            len(drawing_annotations.get("manufacturing_notes", [])),
            len(drawing_annotations.get("text_annotations", []))
        ]),
        "note": (
            "Data files are ready for the interactive viewer. "
            "This does not mean every annotation has a confirmed "
            "3D geometry association."
        )
    }

    mark_stage(
        "interactive_viewer_data",
        "completed",
        details=viewer_report
    )

    return {
        "drawing_annotations": drawing_annotations,
        "geometry": geometry_data,
        "normalized": normalized_data,
        "candidates": candidate_data,
        "context": context_output,
        "correspondence": correspondence_output,
        "confidence": confidence_output,
        "viewer": viewer_report
    }


# ============================================================
# PIPELINE REPORT
# ============================================================

def write_pipeline_report(viewer_report):

    report = {
        "project": "Context_Aware_CAD_Mapping",
        "pipeline": "Interactive 3D STEP PMI Viewer",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "input": {
            "drawing": str(DRAWING_PATH),
            "step_file": str(STEP_PATH),
            "step_extension": STEP_PATH.suffix.lower()
        },

        "objective": {
            "interactive_3d_step_pmi_viewer": {
                "status": "data_ready",
                "details": viewer_report
            }
        },

        "stages": PIPELINE_STATUS,

        "important_limitations": [
            "Automatic correspondence is candidate generation, not proof.",
            "Dimensions without a linked feature need manual association.",
            "GD&T recognition depends on the drawing recognition output.",
            "Surface finish and notes need explicit geometry associations.",
            "Heuristic scores are not calibrated probabilities.",
            "STEP units must be verified before dimensional comparison."
        ]
    }

    save_json(report, OUTPUT_PIPELINE_REPORT)

    return report


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_pipeline_summary():

    print("\n" + "=" * 70)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 70)

    for stage, result in PIPELINE_STATUS.items():
        print(
            f"{stage:38} : {result['status']}"
        )

    print("\nOUTPUTS")
    print("2D annotations       :", OUTPUT_2D)
    print("3D geometry          :", OUTPUT_3D)
    print("Face mesh            :", OUTPUT_FACE_MESH)
    print("Normalized features  :", OUTPUT_NORMALIZED)
    print("Candidate mappings   :", OUTPUT_CANDIDATES)
    print("Context reasoning    :", OUTPUT_CONTEXT)
    print("Final correspondence :", OUTPUT_CORRESPONDENCE)
    print("Confidence           :", OUTPUT_CONFIDENCE)
    print("Pipeline report      :", OUTPUT_PIPELINE_REPORT)


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main():

    try:
        results = run_viewer_pipeline()

        report = write_pipeline_report(
            results["viewer"]
        )

        print_pipeline_summary()

        print("\nINTERACTIVE 3D PMI VIEWER")
        print("Starting local review application...")

        review_server = PMIReviewServer(
            project_root=PROJECT_ROOT,
            drawing_path=DRAWING_PATH,
            step_path=STEP_PATH
        )

        review_server.serve_forever()

        return report

    except KeyboardInterrupt:
        print("\nViewer stopped by user.")

    except Exception as error:
        print("\nPIPELINE FAILED")
        print(type(error).__name__, ":", error)
        raise


if __name__ == "__main__":
    main()
