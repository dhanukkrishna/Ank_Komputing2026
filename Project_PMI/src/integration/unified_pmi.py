
import json
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"
GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
RECOGNITION_FILE = ROOT / "outputs/3d/3d_recognition.json"

OUTPUT_DIR = ROOT / "outputs/unified"

CORRESPONDENCE_FILE = (
    OUTPUT_DIR / "correspondence_candidates.json"
)

RADIUS_CORRESPONDENCE_FILE = (
    OUTPUT_DIR / "radius_correspondence_candidates.json"
)

OUTPUT_FILE = OUTPUT_DIR / "unified_pmi.json"


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def get_drawing_object(data):
    if isinstance(data, list):
        if not data:
            raise ValueError(
                "Drawing JSON is an empty list."
            )

        return data[0]

    if isinstance(data, dict):
        return data

    raise TypeError(
        "Unexpected drawing JSON format."
    )


# ============================================================
# NORMALIZE DRAWING ANNOTATIONS
# ============================================================

def normalize_dimensions(records):
    result = []

    for index, record in enumerate(records, start=1):
        result.append({
            "annotation_id": f"DIM_{index:03d}",
            "annotation_type": "dimension",
            "view_id": record.get("view_id"),
            "value": record.get("value"),
            "dimension_type": record.get("type"),
            "feature_description": record.get("feature"),
            "source": "2d_drawing_recognition"
        })

    return result


def normalize_text_annotations(records):
    result = []

    for index, record in enumerate(records, start=1):
        result.append({
            "annotation_id": f"TEXT_{index:03d}",
            "annotation_type": "text",
            "view_id": record.get("view_id"),
            "text": record.get("text"),
            "source": "2d_drawing_recognition"
        })

    return result


def normalize_gdt_annotations(records):
    result = []

    for index, record in enumerate(records, start=1):
        result.append({
            "annotation_id": f"GDT_{index:03d}",
            "annotation_type": "gdt",
            "view_id": record.get("view_id"),
            "symbol": record.get("symbol"),
            "tolerance": record.get("tolerance"),
            "datum_reference": record.get("datum_reference"),
            "applied_to": record.get("applied_to"),
            "source": "2d_drawing_recognition"
        })

    return result


def normalize_manufacturing_notes(records):
    result = []

    for index, record in enumerate(records, start=1):

        if isinstance(record, dict):
            note = record
        else:
            note = {
                "text": str(record)
            }

        result.append({
            "annotation_id": f"NOTE_{index:03d}",
            "annotation_type": "manufacturing_note",
            "content": note,
            "source": "2d_drawing_recognition"
        })

    return result


# ============================================================
# INDEX 3D FACE INFORMATION
# ============================================================

def index_faces(geometry_data, recognition_data):

    geometry_faces = {}

    for face in geometry_data:

        face_id = face.get("face_id")

        if face_id is not None:
            geometry_faces[face_id] = face

    recognition_faces = {}

    if isinstance(recognition_data, dict):

        for face in recognition_data.get("faces", []):

            face_id = face.get("face_id")

            if face_id is not None:
                recognition_faces[face_id] = face

    indexed_faces = {}

    for face_id, geometry in geometry_faces.items():

        recognition = recognition_faces.get(
            face_id,
            {}
        )

        indexed_faces[str(face_id)] = {
            "face_id": face_id,

            "analytic_geometry": geometry,

            "recognition": {
                "predicted_class": recognition.get(
                    "predicted_class"
                ),
                "confidence": recognition.get(
                    "confidence"
                ),
                "class_probabilities": recognition.get(
                    "class_probabilities"
                )
            }
        }

    return indexed_faces


# ============================================================
# DIAMETER CORRESPONDENCE INTEGRATION
# ============================================================

def integrate_correspondences(
    correspondence_data,
    indexed_faces
):

    integrated = []

    for item in correspondence_data.get(
        "correspondences",
        []
    ):

        candidates = []

        for candidate in item.get("candidates", []):

            face_ids = candidate.get(
                "face_ids",
                []
            )

            candidate_faces = []

            for face_id in face_ids:

                face = indexed_faces.get(
                    str(face_id)
                )

                if face:
                    candidate_faces.append(face)

            candidates.append({

                "face_ids": face_ids,

                "face_count": candidate.get(
                    "face_count"
                ),

                "diameter": candidate.get(
                    "diameter"
                ),

                "radius": candidate.get(
                    "radius"
                ),

                "axis_origin": candidate.get(
                    "axis_origin"
                ),

                "axis_direction": candidate.get(
                    "axis_direction"
                ),

                "axial_extent": candidate.get(
                    "axial_extent"
                ),

                "cylindrical_coverage": candidate.get(
                    "cylindrical_coverage"
                ),

                "score": candidate.get(
                    "score"
                ),

                "score_type": "heuristic_geometric_score",

                "geometric_evidence": {
                    "radius_score": candidate.get(
                        "radius_score"
                    ),

                    "extent_score": candidate.get(
                        "extent_score"
                    ),

                    "coverage_score": candidate.get(
                        "coverage_score"
                    )
                },

                "faces": candidate_faces
            })

        integrated.append({

            "drawing_feature": item.get(
                "feature"
            ),

            "dimension_text": item.get(
                "dimension_text"
            ),

            "target_diameter": item.get(
                "target_diameter"
            ),

            "expected_count": item.get(
                "expected_count"
            ),

            "view_id": item.get(
                "view"
            ),

            "correspondence_status": item.get(
                "status"
            ),

            "candidates": candidates,

            "interpretation": (
                "Candidate matches generated from geometric "
                "evidence. Scores are heuristic and are not "
                "probabilities."
            )
        })

    return integrated


# ============================================================
# RADIUS ANNOTATION ID MATCHING
# ============================================================

def find_radius_annotation_id(
    item,
    normalized_dimensions
):

    view_id = item.get("view_id")

    drawing_value = str(
        item.get("drawing_value") or ""
    ).strip().upper()

    feature_description = str(
        item.get("drawing_feature_description") or ""
    ).strip().lower()

    for dimension in normalized_dimensions:

        same_view = (
            dimension.get("view_id") == view_id
        )

        same_value = (
            str(dimension.get("value") or "")
            .strip()
            .upper()
            == drawing_value
        )

        same_feature = (
            str(dimension.get("feature_description") or "")
            .strip()
            .lower()
            == feature_description
        )

        if same_view and same_value and same_feature:

            return dimension.get(
                "annotation_id"
            )

    return None


# ============================================================
# RADIUS CORRESPONDENCE INTEGRATION
# ============================================================

def integrate_radius_correspondences(
    radius_data,
    indexed_faces,
    normalized_dimensions
):

    integrated = []

    for item in radius_data.get(
        "correspondences",
        []
    ):

        annotation_id = find_radius_annotation_id(
            item,
            normalized_dimensions
        )

        # --------------------------------------------
        # Integrate selected radius candidates
        # --------------------------------------------

        candidates = []

        for candidate in item.get(
            "candidates",
            []
        ):

            face_ids = candidate.get(
                "face_ids",
                []
            )

            linked_faces = []

            for face_id in face_ids:

                face = indexed_faces.get(
                    str(face_id)
                )

                if face:
                    linked_faces.append(face)

            candidates.append({

                "face_ids": face_ids,

                "face_count": len(face_ids),

                "radius_values": candidate.get(
                    "radius_values"
                ),

                "mean_radius": candidate.get(
                    "mean_radius"
                ),

                "total_area": candidate.get(
                    "total_area"
                ),

                "axis": candidate.get(
                    "axis"
                ),

                "connected_surface_groups": candidate.get(
                    "connected_surface_groups"
                ),

                "candidate_type": candidate.get(
                    "candidate_type"
                ),

                "interpretation": candidate.get(
                    "interpretation"
                ),

                "faces": linked_faces
            })

        # --------------------------------------------
        # Preserve excluded candidates and reasons
        # --------------------------------------------

        excluded_candidates = []

        for excluded in item.get(
            "excluded_candidates",
            []
        ):

            face_ids = excluded.get(
                "face_ids",
                []
            )

            linked_faces = []

            for face_id in face_ids:

                face = indexed_faces.get(
                    str(face_id)
                )

                if face:
                    linked_faces.append(face)

            excluded_candidates.append({

                "face_ids": face_ids,

                "reason": excluded.get(
                    "reason"
                ),

                "faces": linked_faces
            })

        # --------------------------------------------
        # Final integrated radius record
        # --------------------------------------------

        integrated.append({

            "annotation_id": annotation_id,

            "annotation_type": "radius_dimension",

            "view_id": item.get(
                "view_id"
            ),

            "drawing_value": item.get(
                "drawing_value"
            ),

            "expected_radius": item.get(
                "expected_radius"
            ),

            "drawing_feature_description": item.get(
                "drawing_feature_description"
            ),

            "status": item.get(
                "status"
            ),

            "matching_method": item.get(
                "matching_method",
                []
            ),

            "semantic_assignment": item.get(
                "semantic_assignment"
            ),

            "score_interpretation": item.get(
                "score_interpretation"
            ),

            "candidates": candidates,

            "excluded_candidates": excluded_candidates
        })

    return integrated


# ============================================================
# MAIN PMI INTEGRATION
# ============================================================

def main():

    print("=" * 60)
    print("UNIFIED PMI INTEGRATION")
    print("=" * 60)

    # --------------------------------------------
    # Load input files
    # --------------------------------------------

    print("\nLoading PMI data...")

    drawing_data = load_json(
        DRAWING_FILE
    )

    geometry_data = load_json(
        GEOMETRY_FILE
    )

    recognition_data = load_json(
        RECOGNITION_FILE
    )

    correspondence_data = load_json(
        CORRESPONDENCE_FILE
    )

    radius_correspondence_data = load_json(
        RADIUS_CORRESPONDENCE_FILE
    )

    drawing = get_drawing_object(
        drawing_data
    )

    # --------------------------------------------
    # Normalize 2D annotations
    # --------------------------------------------

    print("\nNormalizing drawing annotations...")

    annotations = {

        "dimensions": normalize_dimensions(
            drawing.get("dimensions", [])
        ),

        "text_annotations": normalize_text_annotations(
            drawing.get("text_annotations", [])
        ),

        "gdt_annotations": normalize_gdt_annotations(
            drawing.get("gdt_annotations", [])
        ),

        "manufacturing_notes": normalize_manufacturing_notes(
            drawing.get("manufacturing_notes", [])
        )
    }

    # --------------------------------------------
    # Index 3D faces
    # --------------------------------------------

    print("\nIndexing 3D faces...")

    indexed_faces = index_faces(
        geometry_data,
        recognition_data
    )

    print(
        f"3D faces loaded: {len(indexed_faces)}"
    )

    # --------------------------------------------
    # Integrate diameter correspondences
    # --------------------------------------------

    print("\nIntegrating diameter correspondences...")

    integrated_correspondences = integrate_correspondences(
        correspondence_data,
        indexed_faces
    )

    # --------------------------------------------
    # Integrate radius correspondences
    # --------------------------------------------

    print("\nIntegrating radius correspondences...")

    integrated_radius_correspondences = (
        integrate_radius_correspondences(
            radius_correspondence_data,
            indexed_faces,
            annotations["dimensions"]
        )
    )

    # --------------------------------------------
    # Preserve drawing uncertainties
    # --------------------------------------------

    uncertainties = drawing.get(
        "uncertainties",
        []
    )

    # --------------------------------------------
    # Preserve datum references
    # --------------------------------------------

    datum_references = [

        {
            "datum_reference": item.get(
                "datum_reference"
            ),

            "applied_to": item.get(
                "applied_to"
            ),

            "view_id": item.get(
                "view_id"
            ),

            "source": "2d_drawing_recognition",

            "verification_status": (
                "drawing_derived_not_3d_verified"
            )
        }

        for item in drawing.get(
            "gdt_annotations",
            []
        )

        if item.get("symbol") == "datum"
    ]

    # --------------------------------------------
    # Integration summary
    # --------------------------------------------

    integration_summary = {

        "total_2d_dimensions": len(
            annotations["dimensions"]
        ),

        "total_text_annotations": len(
            annotations["text_annotations"]
        ),

        "total_gdt_annotations": len(
            annotations["gdt_annotations"]
        ),

        "total_manufacturing_notes": len(
            annotations["manufacturing_notes"]
        ),

        "total_3d_faces": len(
            indexed_faces
        ),

        "total_correspondence_features": len(
            integrated_correspondences
        ),

        "total_radius_correspondence_features": len(
            integrated_radius_correspondences
        ),

        "total_radius_candidate_groups": sum(
            len(item["candidates"])
            for item in integrated_radius_correspondences
        )
    }

    # --------------------------------------------
    # Construct unified PMI
    # --------------------------------------------

    unified_pmi = {

        "metadata": {

            "project": drawing.get(
                "drawing_metadata",
                {}
            ).get(
                "title",
                "Unknown"
            ),

            "part_number": drawing.get(
                "drawing_metadata",
                {}
            ).get(
                "part_number"
            ),

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "integration_version": "1.1",

            "units": drawing.get(
                "drawing_metadata",
                {}
            ).get(
                "units"
            ),

            "source": {

                "drawing": str(
                    DRAWING_FILE
                ),

                "analytic_geometry": str(
                    GEOMETRY_FILE
                ),

                "recognition": str(
                    RECOGNITION_FILE
                ),

                "correspondence": str(
                    CORRESPONDENCE_FILE
                ),

                "radius_correspondence": str(
                    RADIUS_CORRESPONDENCE_FILE
                )
            }
        },

        "drawing_metadata": drawing.get(
            "drawing_metadata",
            {}
        ),

        "views": drawing.get(
            "views",
            []
        ),

        "geometric_features_2d": drawing.get(
            "geometric_features",
            []
        ),

        "annotations": annotations,

        "3d_faces": {

            "total_faces": len(
                indexed_faces
            ),

            "faces": indexed_faces
        },

        # Diameter correspondence results
        "3d_correspondences": (
            integrated_correspondences
        ),

        # Radius correspondence results
        "3d_radius_correspondences": (
            integrated_radius_correspondences
        ),

        "datum_references": datum_references,

        "uncertainties": uncertainties,

        "integration_summary": integration_summary
    }

    # --------------------------------------------
    # Save unified PMI JSON
    # --------------------------------------------

    save_json(
        unified_pmi,
        OUTPUT_FILE
    )

    # --------------------------------------------
    # Print results
    # --------------------------------------------

    print("\n" + "=" * 60)
    print("UNIFIED PMI INTEGRATION COMPLETED")
    print("=" * 60)

    print(
        f"\nOutput file: {OUTPUT_FILE}"
    )

    print("\nINTEGRATION SUMMARY")

    for key, value in integration_summary.items():

        print(
            f"{key}: {value}"
        )

    print("\nRadius correspondence statuses:")

    for item in integrated_radius_correspondences:

        print(
            f"{item['drawing_value']} "
            f"({item['view_id']}): "
            f"{item['status']} "
            f"| Candidates: {len(item['candidates'])}"
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
