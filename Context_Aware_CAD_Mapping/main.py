
"""
Context-Aware CAD Mapping
-------------------------
Main orchestration pipeline for:

Objective 1:
    Interactive PMI Viewer
    - Original 2D drawing
    - 3D STEP B-rep geometry
    - Drawing annotation extraction
    - 2D-to-3D candidate correspondence
    - Context reasoning
    - Final correspondence ranking
    - Confidence and ambiguity assessment
    - Per-face mesh generation for interactive visualization

Objective 2:
    STEP AP242 with native PMI
    - Export readiness/status reporting
    - Native PMI authoring is a separate stage and is
      NOT claimed to be implemented by the current repository.

Supported input:
    STEP / STP files (AP203 or AP214 geometry input)
    Drawing image (PNG / JPG / JPEG)

Run:
    python main.py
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

OUTPUT_AP242_STATUS = (
    OUTPUT_DIR / "ap242" / "export_status.json"
)

# ============================================================
# EXISTING PROJECT MODULES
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
# GENERAL UTILITIES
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


def validate_inputs():
    if not DRAWING_PATH.exists():
        raise FileNotFoundError(
            f"Drawing file not found: {DRAWING_PATH}"
        )

    if not STEP_PATH.exists():
        raise FileNotFoundError(
            f"STEP file not found: {STEP_PATH}"
        )

    extension = STEP_PATH.suffix.lower()

    if extension not in {".step", ".stp"}:
        raise ValueError(
            "Input model must be a STEP or STP file."
        )

    if DRAWING_PATH.suffix.lower() not in {
        ".png", ".jpg", ".jpeg"
    }:
        raise ValueError(
            "Drawing must be a PNG, JPG, or JPEG image."
        )

    print("Drawing:", DRAWING_PATH)
    print("STEP model:", STEP_PATH)


# ============================================================
# OBJECTIVE 1 — INTERACTIVE PMI VIEWER
# ============================================================

def run_viewer_pipeline():

    print("\nCONTEXT-AWARE CAD MAPPING PIPELINE")

    validate_inputs()

    # --------------------------------------------------------
    # STAGE 1 — INPUT LOADING
    # --------------------------------------------------------

    log_stage(1, "INPUT LOADING")

    drawing_info = load_drawing(DRAWING_PATH)

    step_shape, step_info = load_step(STEP_PATH)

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

    geometry_summary = geometry_data.get(
        "model_metadata", {}
    )

    mark_stage(
        "step_geometry_extraction",
        "completed",
        OUTPUT_3D,
        geometry_summary
    )

    # --------------------------------------------------------
    # STAGE 4 — GEOMETRIC FEATURE CANDIDATES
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
    # STAGE 7 — FACE MESH GENERATION
    # --------------------------------------------------------
    # The existing Three.js viewer requires face_mesh.json.
    # Mesh face IDs must match the face IDs in 3d_geometry.json.

    log_stage(7, "3D FACE MESH GENERATION")

    face_meshes = export_face_meshes(step_shape)

    geometry_face_ids = [
        face["face_id"]
        for face in geometry_data.get("faces", [])
    ]

    mesh_face_ids = [
        face["face_id"]
        for face in face_meshes
    ]

    if geometry_face_ids != mesh_face_ids:
        raise RuntimeError(
            "Face ID mismatch between geometry extraction "
            "and visualization mesh generation."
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
    # STAGE 11 — FINAL CORRESPONDENCE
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
            "Dimensions and GD&T still require annotation-level mapping."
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
    # STAGE 13 — VIEWER READINESS VALIDATION
    # --------------------------------------------------------

    log_stage(13, "INTERACTIVE VIEWER DATA VALIDATION")

    required_viewer_files = [
        OUTPUT_2D,
        OUTPUT_3D,
        OUTPUT_FACE_MESH,
        OUTPUT_NORMALIZED,
        OUTPUT_CORRESPONDENCE,
        OUTPUT_CONFIDENCE
    ]

    missing_files = [
        str(path)
        for path in required_viewer_files
        if not path.exists()
    ]

    if missing_files:
        raise RuntimeError(
            "Viewer data is incomplete:\n"
            + "\n".join(missing_files)
        )

    viewer_report = {
        "viewer": "Interactive PMI Viewer",
        "status": "data_ready",
        "viewer_entry": str(
            PROJECT_ROOT / "visualization" / "index.html"
        ),
        "required_data": [
            str(path.relative_to(PROJECT_ROOT))
            for path in required_viewer_files
        ],
        "note": (
            "Data files are prepared for the existing viewer. "
            "This does not mean every PMI annotation has a "
            "validated 3D association."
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
# OBJECTIVE 2 — STEP AP242 NATIVE PMI
# ============================================================

def write_ap242_status_report():

    """
    This repository branch does not yet contain a native
    AP242 PMI authoring/export implementation.

    Do not rename an AP203/AP214 file to .ap242 or claim that
    drawing annotations have been written into STEP.

    This report records the current implementation status.
    """

    log_stage(14, "STEP AP242 NATIVE PMI EXPORT STATUS")

    status = {
        "objective": "STEP AP242 with native PMI",
        "status": "not_implemented",
        "input_step": str(STEP_PATH),
        "output_step": None,
        "native_pmi_exported": False,
        "semantic_pmi": "pending",
        "dimensional_tolerances": "pending",
        "gdt_and_datums": "pending",
        "surface_finish": "pending",
        "geometry_associations": "pending",
        "export_validation": "pending",
        "reason": (
            "The current repository extracts STEP B-rep geometry "
            "using STEPControl_Reader but does not yet implement "
            "AP242 PMI authoring through an XDE/STEPCAF export path."
        ),
        "required_future_components": [
            "AP242 document and product structure creation",
            "Native semantic PMI entities",
            "Dimensional tolerance authoring",
            "GD&T and datum reference authoring",
            "PMI-to-face/edge geometry association",
            "STEPCAFControl_Writer AP242 export configuration",
            "Re-import and validation of exported PMI"
        ]
    }

    save_json(status, OUTPUT_AP242_STATUS)

    mark_stage(
        "ap242_native_pmi_export",
        "not_implemented",
        OUTPUT_AP242_STATUS,
        {
            "native_pmi_exported": False
        }
    )

    return status


# ============================================================
# FINAL PIPELINE REPORT
# ============================================================

def write_pipeline_report(viewer_report, ap242_status):

    report = {
        "project": "Context_Aware_CAD_Mapping",
        "pipeline": "Drawing-linked PMI and AP242",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input": {
            "drawing": str(DRAWING_PATH),
            "step_file": str(STEP_PATH),
            "step_extension": STEP_PATH.suffix.lower()
        },
        "objectives": {
            "interactive_pmi_viewer": {
                "status": "data_ready",
                "details": viewer_report
            },
            "step_ap242_native_pmi": {
                "status": ap242_status["status"],
                "details": ap242_status
            }
        },
        "stages": PIPELINE_STATUS,
        "important_limitations": [
            "Current drawing-to-3D matching primarily handles geometric features.",
            "Dimensions, GD&T, datums, surface finish and notes need dedicated PMI association.",
            "Current correspondence scores are heuristic, not probabilities.",
            "STEP native units must be identified and normalized.",
            "AP242 native PMI authoring/export is not implemented yet.",
            "Viewer readiness means required data files exist, not that every PMI link is validated."
        ]
    }

    save_json(report, OUTPUT_PIPELINE_REPORT)

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        viewer_results = run_viewer_pipeline()

        ap242_status = write_ap242_status_report()

        report = write_pipeline_report(
            viewer_results["viewer"],
            ap242_status
        )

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
        print("AP242 status         :", OUTPUT_AP242_STATUS)
        print("Pipeline report      :", OUTPUT_PIPELINE_REPORT)

        print("\nINTERACTIVE VIEWER")
        print("Starting local review application...")

        review_server = PMIReviewServer(
            project_root=PROJECT_ROOT,
            drawing_path=DRAWING_PATH,
            step_path=STEP_PATH,
        )

        review_server.serve_forever()
        print("\nAP242 STATUS")
        print("Native PMI export:", ap242_status["status"])

        print("\nPipeline execution completed.")

        return report

    except Exception as error:

        print("\nPIPELINE FAILED")
        print(type(error).__name__, ":", error)

        raise


if __name__ == "__main__":
    main()
