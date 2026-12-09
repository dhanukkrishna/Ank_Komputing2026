
"""
Confidence Assessment
---------------------
Assesses evidence strength and mapping identifiability separately.

IMPORTANT:
- Outputs are heuristic assessment indices, not probabilities.
- Strong candidate evidence does not necessarily mean a unique match.
- STEP units remain unverified; dimensional evidence is not assumed.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_DIR = PROJECT_ROOT / "outputs" / "mapping"

INPUT_CORRESPONDENCE = (
    MAPPING_DIR / "final_correspondence.json"
)

INPUT_NORMALIZED = (
    MAPPING_DIR / "normalized_features.json"
)

OUTPUT_FILE = (
    MAPPING_DIR / "confidence_assessment.json"
)

STRONG_CONTEXT_THRESHOLD = 0.85
SCORE_MARGIN_SCALE = 0.20


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# GENERAL UTILITIES
# ============================================================

def safe_float(value):
    try:
        if value is None:
            return None

        return float(value)

    except (TypeError, ValueError):
        return None


def clamp(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def has_evidence(value):
    if value is None:
        return False

    if isinstance(value, (dict, list, str)):
        return len(value) > 0

    return True


# ============================================================
# REFERENCE INDEXES
# ============================================================

def build_reference_indexes(normalized_data):

    drawing_features = (
        normalized_data
        .get("drawing_2d", {})
        .get("features", [])
    )

    cad_features = (
        normalized_data
        .get("model_3d", {})
        .get("features", [])
    )

    drawing_index = {
        item.get("feature_id"): item
        for item in drawing_features
        if item.get("feature_id")
    }

    cad_index = {
        item.get("feature_id"): item
        for item in cad_features
        if item.get("feature_id")
    }

    return drawing_index, cad_index


# ============================================================
# CANDIDATE EVIDENCE ASSESSMENT
# ============================================================

def assess_candidate_evidence(candidate):

    components = candidate.get(
        "context_components", {}
    )

    evidence = candidate.get(
        "evidence", {}
    )

    coverage = {
        "topology": (
            has_evidence(evidence.get("topology"))
            and safe_float(
                components.get("topology")
            ) is not None
        ),

        "symmetry": (
            safe_float(
                components.get("symmetry")
            ) is not None
        ),

        "cross_feature": (
            safe_float(
                components.get("cross_feature")
            ) is not None
        ),

        "semantic": (
            safe_float(
                components.get("semantic")
            ) is not None
        ),

        "quantity": has_evidence(
            evidence.get("quantity")
        )
    }

    available = sum(coverage.values())
    total = len(coverage)

    coverage_ratio = (
        available / total
        if total else 0.0
    )

    context_score = safe_float(
        candidate.get("context_score")
    )

    if context_score is None:
        context_score = 0.0

    context_score = clamp(context_score)

    # This is an evidence-strength index, not a probability.
    strength_index = (
        0.70 * context_score
        + 0.30 * coverage_ratio
    )

    return {
        "context_score": round(context_score, 4),

        "evidence_coverage": coverage,

        "available_evidence_categories": available,

        "total_evidence_categories": total,

        "evidence_coverage_ratio": round(
            coverage_ratio, 4
        ),

        "candidate_evidence_strength_index": round(
            strength_index, 4
        ),

        "index_interpretation": (
            "Heuristic index; not a calibrated probability."
        )
    }


# ============================================================
# MAPPING IDENTIFIABILITY
# ============================================================

def assess_mapping_identifiability(feature):

    decision = feature.get("decision")

    candidate_count = feature.get(
        "candidate_count", 0
    )

    ranking = feature.get("ranking", {})

    margin = safe_float(
        ranking.get("score_margin")
    )

    if decision == "supported_candidate_group":

        index = 0.90

        explanation = (
            "A group is supported by quantity and spatial "
            "symmetry evidence. Individual one-to-one "
            "assignments are not implied."
        )

    elif decision == "single_supported_candidate":

        index = 0.75

        explanation = (
            "Only one supported candidate was generated. "
            "Independent validation is still required."
        )

    elif decision == "leading_candidate":

        if margin is None:
            index = 0.0
        else:
            index = clamp(
                margin / SCORE_MARGIN_SCALE
            )

        explanation = (
            "Identifiability is based on separation "
            "from the second-ranked candidate."
        )

    elif decision == "ambiguous":

        if margin is None:
            index = 0.0
        else:
            index = clamp(
                margin / SCORE_MARGIN_SCALE
            )

        explanation = (
            "Multiple alternatives remain. A small or zero "
            "score margin indicates poor candidate separation."
        )

    elif decision == "weak_candidate":

        index = 0.20

        explanation = (
            "The available candidate evidence is weak."
        )

    else:

        index = 0.0

        explanation = (
            "No compatible candidate is currently available."
        )

    return {
        "mapping_identifiability_index": round(
            index, 4
        ),

        "decision": decision,

        "candidate_count": candidate_count,

        "score_margin": margin,

        "explanation": explanation,

        "index_interpretation": (
            "Heuristic identifiability index; not a probability."
        )
    }


# ============================================================
# RECOGNITION RELIABILITY
# ============================================================

def assess_recognition_reliability(
    feature,
    drawing_index,
    cad_index
):

    drawing_id = feature.get(
        "drawing_feature_id"
    )

    drawing_record = drawing_index.get(
        drawing_id, {}
    )

    drawing_confidence = safe_float(
        drawing_record.get("recognition_confidence")
    )

    candidate_recognition_scores = []

    for candidate in feature.get("candidates", []):

        cad_id = candidate.get("cad_feature_id")

        cad_record = cad_index.get(cad_id, {})

        score = safe_float(
            cad_record.get("recognition_score")
        )

        if score is not None:
            candidate_recognition_scores.append({
                "cad_feature_id": cad_id,
                "recognition_score": round(
                    clamp(score), 4
                ),
                "score_type": cad_record.get(
                    "score_type",
                    "unspecified"
                )
            })

    return {
        "drawing_recognition_confidence": (
            round(clamp(drawing_confidence), 4)
            if drawing_confidence is not None
            else None
        ),

        "cad_recognition_scores": (
            candidate_recognition_scores
        ),

        "note": (
            "Original recognition scores are reported separately. "
            "They are not treated as calibrated probabilities."
        )
    }


# ============================================================
# FEATURE-LEVEL CONFIDENCE PROFILE
# ============================================================

def assess_feature(
    feature,
    drawing_index,
    cad_index
):

    candidates = feature.get("candidates", [])

    candidate_assessments = []

    for candidate in candidates:

        candidate_assessments.append({
            "cad_feature_id": candidate.get(
                "cad_feature_id"
            ),

            "rank": candidate.get("rank"),

            "assessment": assess_candidate_evidence(
                candidate
            )
        })

    best_evidence = (
        max(
            (
                item["assessment"][
                    "candidate_evidence_strength_index"
                ]
                for item in candidate_assessments
            ),
            default=None
        )
    )

    identifiability = assess_mapping_identifiability(
        feature
    )

    recognition = assess_recognition_reliability(
        feature,
        drawing_index,
        cad_index
    )

    if best_evidence is None:

        evidence_label = "not_assessable"

    elif best_evidence >= 0.80:

        evidence_label = "strong_candidate_evidence"

    elif best_evidence >= 0.60:

        evidence_label = "moderate_candidate_evidence"

    else:

        evidence_label = "limited_candidate_evidence"

    identifiability_index = identifiability[
        "mapping_identifiability_index"
    ]

    if (
        best_evidence is not None
        and best_evidence >= 0.80
        and identifiability_index < 0.50
    ):

        overall_label = "strong_evidence_but_ambiguous"

    elif (
        best_evidence is not None
        and best_evidence >= 0.80
        and identifiability_index >= 0.75
    ):

        overall_label = "strong_evidence_and_identifiability"

    elif best_evidence is None:

        overall_label = "not_assessable"

    elif best_evidence >= 0.60:

        overall_label = "moderate_or_unresolved"

    else:

        overall_label = "limited_evidence"

    return {
        "drawing_feature_id": feature.get(
            "drawing_feature_id"
        ),

        "drawing_feature_type": feature.get(
            "drawing_feature_type"
        ),

        "correspondence_decision": feature.get(
            "decision"
        ),

        "candidate_evidence_label": evidence_label,

        "overall_assessment": overall_label,

        "best_candidate_evidence_strength_index": (
            round(best_evidence, 4)
            if best_evidence is not None
            else None
        ),

        "mapping_identifiability": identifiability,

        "recognition_reliability": recognition,

        "candidate_assessments": candidate_assessments
    }


# ============================================================
# MAIN ASSESSMENT
# ============================================================

def run_confidence_assessment(
    correspondence_data,
    normalized_data
):

    drawing_index, cad_index = (
        build_reference_indexes(normalized_data)
    )

    correspondence_features = correspondence_data.get(
        "correspondences", []
    )

    results = []

    for feature in correspondence_features:

        results.append(
            assess_feature(
                feature,
                drawing_index,
                cad_index
            )
        )

    return results


def build_summary(features):

    summary = {
        "total_features": len(features),
        "strong_evidence_but_ambiguous": 0,
        "strong_evidence_and_identifiability": 0,
        "moderate_or_unresolved": 0,
        "limited_evidence": 0,
        "not_assessable": 0
    }

    for feature in features:

        label = feature.get("overall_assessment")

        if label in summary:
            summary[label] += 1

    return summary


# ============================================================
# EXECUTION
# ============================================================

def main():

    print("\nCONFIDENCE ASSESSMENT")

    print("[1/4] Loading correspondence results...")

    correspondence_data = load_json(
        INPUT_CORRESPONDENCE
    )

    print("[2/4] Loading normalized recognition data...")

    normalized_data = load_json(
        INPUT_NORMALIZED
    )

    print("[3/4] Assessing evidence and identifiability...")

    assessed_features = run_confidence_assessment(
        correspondence_data,
        normalized_data
    )

    summary = build_summary(
        assessed_features
    )

    output_data = {
        "project": "Context-Aware CAD Mapping",

        "module": "Confidence Assessment",

        "status": "completed",

        "method": (
            "Separate assessment of candidate evidence strength, "
            "mapping identifiability, and recognition reliability."
        ),

        "interpretation": (
            "All assessment indices are heuristic. "
            "They are not calibrated probabilities or "
            "statistical confidence intervals."
        ),

        "unit_status": normalized_data.get(
            "unit_compatibility", {}
        ),

        "summary": summary,

        "assessments": assessed_features,

        "method_notes": [
            "Strong candidate evidence does not guarantee a unique mapping.",
            "Mapping identifiability is assessed separately from evidence strength.",
            "Original 2D and 3D recognition scores are preserved separately.",
            "No dimensional evidence is assumed while STEP units are unverified.",
            "No correspondence is promoted to confirmed by this module."
        ]
    }

    save_json(
        output_data,
        OUTPUT_FILE
    )

    print("[4/4] Confidence assessment completed.")

    print("\nASSESSMENT SUMMARY")

    for key, value in summary.items():

        print(
            f"{key.replace('_', ' ').title():45}: {value}"
        )

    print("\nFEATURE ASSESSMENTS")

    for feature in assessed_features:

        print(
            f"{feature['drawing_feature_id']} | "
            f"{feature['correspondence_decision']} | "
            f"{feature['overall_assessment']}"
        )

    print("\nSaved output:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()

