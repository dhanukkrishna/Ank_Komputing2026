
"""
Unified PMI schema for 2D drawing and 3D STEP recognition.
"""

from datetime import datetime, timezone
from typing import Any, Dict


SCHEMA_VERSION = "1.0.0"


def build_unified_pmi(
    recognition_2d: Any,
    recognition_3d: Dict[str, Any],
    feature_graph: Dict[str, Any] = None
) -> Dict[str, Any]:

    # 2D JSON is a list containing one drawing dictionary.
    if isinstance(recognition_2d, list):
        if len(recognition_2d) != 1:
            raise ValueError(
                f"Expected one 2D drawing, found {len(recognition_2d)}"
            )
        drawing = recognition_2d[0]
    elif isinstance(recognition_2d, dict):
        drawing = recognition_2d
    else:
        raise TypeError("Invalid 2D recognition format")

    if not isinstance(drawing, dict):
        raise TypeError("The 2D drawing entry must be a dictionary")

    if not isinstance(recognition_3d, dict):
        raise TypeError("recognition_3d must be a dictionary")

    # Extract 2D information.
    drawing_metadata = drawing.get("drawing_metadata", {})
    views = drawing.get("views", [])
    geometric_features = drawing.get("geometric_features", [])
    dimensions = drawing.get("dimensions", [])
    gdt_annotations = drawing.get("gdt_annotations", [])
    text_annotations = drawing.get("text_annotations", [])
    manufacturing_notes = drawing.get("manufacturing_notes", [])
    drawing_uncertainties = drawing.get("uncertainties", [])

    # Extract 3D information.
    faces = recognition_3d.get("faces", [])
    statistics = recognition_3d.get("statistics", {})
    model_info = recognition_3d.get("model", {})

    # Adjacencies may be stored in a separate graph JSON.
    if feature_graph is None:
        feature_graph = {}

    adjacencies = feature_graph.get(
    "face_adjacency",
    feature_graph.get(
        "adjacencies",
        feature_graph.get("edges", [])
    )
)
    # Build unified document.
    unified = {
        "schema_version": SCHEMA_VERSION,

        "document_info": {
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "project": "2D-3D Integrated PMI Recognition",
            "integration_status": "recognition_combined"
        },

        "part_info": {
            "drawing_metadata": drawing_metadata,
            "model_info": model_info
        },

        "drawing_2d": {
            "views": views,
            "geometric_features": geometric_features,
            "dimensions": dimensions,
            "gdt_annotations": gdt_annotations,
            "text_annotations": text_annotations,
            "manufacturing_notes": manufacturing_notes
        },

        "model_3d": {
            "statistics": statistics,
            "total_faces": len(faces),
            "faces": faces,
            "adjacencies": adjacencies
        },

        "correspondences": {
            "status": "not_performed",
            "matches": []
        },

        "uncertainties": {
            "drawing": drawing_uncertainties,
            "correspondence": []
        },

        "sources": {
            "recognition_2d": recognition_2d,
            "recognition_3d": recognition_3d,
            "feature_graph": feature_graph
        }
    }

    return unified


def validate_unified_pmi(document: Dict[str, Any]) -> None:

    required_sections = [
        "schema_version",
        "document_info",
        "part_info",
        "drawing_2d",
        "model_3d",
        "correspondences",
        "uncertainties",
        "sources"
    ]

    for section in required_sections:
        if section not in document:
            raise ValueError(f"Missing section: {section}")

    if not isinstance(document["drawing_2d"], dict):
        raise TypeError("drawing_2d must be a dictionary")

    if not isinstance(document["model_3d"], dict):
        raise TypeError("model_3d must be a dictionary")

    if not isinstance(
        document["correspondences"]["matches"], list
    ):
        raise TypeError("Correspondence matches must be a list")
