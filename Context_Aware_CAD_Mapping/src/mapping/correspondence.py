
"""
Final Correspondence Engine
--------------------------
Combines context-reasoning results into a structured 2D-3D
correspondence report.

Design principles:
1. Rank candidates using context scores.
2. Preserve all candidate alternatives.
3. Detect supported multi-feature groups when drawing quantity
   and spatial symmetry evidence agree.
4. Keep unresolved matches explicitly ambiguous.
5. Do not claim that heuristic scores are probabilities.
6. Do not compare dimensions while STEP units are unverified.
"""

import json
import re
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CONTEXT = (
    PROJECT_ROOT
    / "outputs"
    / "mapping"
    / "context_reasoning.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "mapping"

OUTPUT_FILE = (
    OUTPUT_DIR / "final_correspondence.json"
)

SUPPORTED_SCORE_THRESHOLD = 0.72
STRONG_SCORE_THRESHOLD = 0.85
MINIMUM_SCORE_MARGIN = 0.12
SYMMETRY_THRESHOLD = 0.75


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
        return float(value)
    except (TypeError, ValueError):
        return None


def get_expected_quantity(description):

    if not description:
        return None

    text = description.lower()

    patterns = {
        2: r"\b(two|2)\b",
        3: r"\b(three|3)\b",
        4: r"\b(four|4)\b",
    }

    for quantity, pattern in patterns.items():

        if re.search(pattern, text):
            return quantity

    return None


def get_candidate_score(candidate):

    scores = candidate.get("context_scores", {})

    score = safe_float(
        scores.get("overall_context_score")
    )

    if score is None:
        return 0.0

    return max(0.0, min(1.0, score))


def get_candidate_components(candidate):

    return candidate.get("context_scores", {})


# ============================================================
# SPATIAL GROUP UTILITIES
# ============================================================

def find_symmetry_relationship(
    feature_a,
    feature_b,
    spatial_groups
):

    for relationships in spatial_groups.values():

        for relationship in relationships:

            pair = {
                relationship.get("feature_a"),
                relationship.get("feature_b")
            }

            if pair == {feature_a, feature_b}:

                return relationship

    return None


def evaluate_candidate_group(
    candidates,
    expected_quantity,
    spatial_groups
):

    """
    A candidate group is supported only when:

    - The drawing explicitly states its quantity.
    - The candidate count matches that quantity.
    - Every candidate has sufficient context support.
    - The candidates have strong pairwise spatial symmetry.

    This is still a heuristic group-level decision.
    """

    if expected_quantity is None:
        return {
            "supported": False,
            "reason": (
                "Drawing does not specify an expected quantity."
            )
        }

    if len(candidates) != expected_quantity:

        return {
            "supported": False,
            "reason": (
                "Candidate count does not match drawing quantity."
            )
        }

    for candidate in candidates:

        if (
            get_candidate_score(candidate)
            < SUPPORTED_SCORE_THRESHOLD
        ):

            return {
                "supported": False,
                "reason": (
                    "At least one candidate has insufficient "
                    "context support."
                )
            }

    feature_ids = [
        candidate["cad_feature_id"]
        for candidate in candidates
    ]

    symmetry_relationships = []

    for i in range(len(feature_ids)):

        for j in range(i + 1, len(feature_ids)):

            relationship = find_symmetry_relationship(
                feature_ids[i],
                feature_ids[j],
                spatial_groups
            )

            if relationship is None:

                return {
                    "supported": False,
                    "reason": (
                        "A spatial symmetry relationship "
                        "between candidates was not found."
                    )
                }

            symmetry_score = safe_float(
                relationship.get("score")
            )

            if (
                symmetry_score is None
                or symmetry_score < SYMMETRY_THRESHOLD
            ):

                return {
                    "supported": False,
                    "reason": (
                        "Candidate group does not have "
                        "sufficient symmetry support."
                    )
                }

            symmetry_relationships.append(
                relationship
            )

    return {
        "supported": True,
        "reason": (
            "Drawing quantity, candidate quantity, "
            "context scores, and spatial symmetry agree."
        ),
        "symmetry_relationships": symmetry_relationships
    }


# ============================================================
# CANDIDATE RANKING
# ============================================================

def rank_candidates(candidates):

    ranked = sorted(
        candidates,
        key=lambda item: (
            get_candidate_score(item),
            item.get("cad_feature_id", "")
        ),
        reverse=True
    )

    results = []

    for rank, candidate in enumerate(ranked, start=1):

        score = get_candidate_score(candidate)

        results.append({

            "rank": rank,

            "cad_feature_id": candidate.get(
                "cad_feature_id"
            ),

            "cad_feature_type": candidate.get(
                "cad_feature_type"
            ),

            "source_face_ids": candidate.get(
                "source_face_ids", []
            ),

            "context_score": round(score, 4),

            "score_type": "heuristic_not_probability",

            "context_components": (
                get_candidate_components(candidate)
            ),

            "evidence": candidate.get(
                "evidence", {}
            ),

            "original_candidate_status": candidate.get(
                "mapping_status"
            )
        })

    return results


# ============================================================
# INDIVIDUAL CORRESPONDENCE DECISION
# ============================================================

def decide_correspondence(
    ranked_candidates,
    group_result
):

    if not ranked_candidates:

        return {
            "decision": "unmatched",
            "selected_candidates": [],
            "reason": (
                "No compatible 3D candidates were generated."
            )
        }

    # A quantity-supported group is treated as a group,
    # not as separate arbitrary one-to-one assignments.
    if group_result.get("supported"):

        return {
            "decision": "supported_candidate_group",

            "selected_candidates": [
                item["cad_feature_id"]
                for item in ranked_candidates
            ],

            "reason": group_result["reason"]
        }

    best = ranked_candidates[0]

    best_score = best["context_score"]

    second_score = (
        ranked_candidates[1]["context_score"]
        if len(ranked_candidates) > 1
        else None
    )

    margin = (
        best_score - second_score
        if second_score is not None
        else None
    )

    # A single candidate can be identified as the leading
    # candidate, but it is not called confirmed.
    if len(ranked_candidates) == 1:

        if best_score >= SUPPORTED_SCORE_THRESHOLD:

            return {
                "decision": "single_supported_candidate",
                "selected_candidates": [
                    best["cad_feature_id"]
                ],
                "reason": (
                    "Only one candidate exists and it has "
                    "sufficient context support. Independent "
                    "validation is still required."
                )
            }

        return {
            "decision": "weak_candidate",
            "selected_candidates": [],
            "reason": (
                "The only candidate has insufficient "
                "context support."
            )
        }

    # A clearly separated best candidate can be ranked
    # as the leading candidate without claiming confirmation.
    if (
        best_score >= STRONG_SCORE_THRESHOLD
        and margin is not None
        and margin >= MINIMUM_SCORE_MARGIN
    ):

        return {
            "decision": "leading_candidate",
            "selected_candidates": [
                best["cad_feature_id"]
            ],
            "reason": (
                "The leading candidate has a strong context "
                "score and sufficient separation from "
                "the second-ranked candidate."
            )
        }

    return {
        "decision": "ambiguous",
        "selected_candidates": [
            item["cad_feature_id"]
            for item in ranked_candidates
        ],
        "reason": (
            "Available evidence does not sufficiently "
            "distinguish the candidate alternatives."
        )
    }


# ============================================================
# MAIN CORRESPONDENCE ENGINE
# ============================================================

def run_correspondence(context_data):

    drawing_features = context_data.get(
        "features", []
    )

    spatial_groups = context_data.get(
        "spatial_groups", {}
    )

    final_features = []

    for drawing_feature in drawing_features:

        drawing_id = drawing_feature.get(
            "drawing_feature_id"
        )

        description = drawing_feature.get(
            "description"
        )

        candidates = drawing_feature.get(
            "candidates", []
        )

        expected_quantity = get_expected_quantity(
            description
        )

        ranked_candidates = rank_candidates(
            candidates
        )

        group_result = evaluate_candidate_group(
            candidates,
            expected_quantity,
            spatial_groups
        )

        decision = decide_correspondence(
            ranked_candidates,
            group_result
        )

        if decision["decision"] in (
            "supported_candidate_group",
            "single_supported_candidate",
            "leading_candidate"
        ):
            status = "candidate_supported"

        elif decision["decision"] == "unmatched":
            status = "unmatched"

        elif decision["decision"] == "weak_candidate":
            status = "weak"

        else:
            status = "ambiguous"

        best_score = (
            ranked_candidates[0]["context_score"]
            if ranked_candidates
            else None
        )

        second_score = (
            ranked_candidates[1]["context_score"]
            if len(ranked_candidates) > 1
            else None
        )

        score_margin = (
            round(best_score - second_score, 4)
            if (
                best_score is not None
                and second_score is not None
            )
            else None
        )

        final_features.append({

            "drawing_feature_id": drawing_id,

            "drawing_feature_type": drawing_feature.get(
                "drawing_feature_type"
            ),

            "description": description,

            "expected_quantity": expected_quantity,

            "candidate_count": len(ranked_candidates),

            "decision": decision["decision"],

            "status": status,

            "selected_candidates": (
                decision["selected_candidates"]
            ),

            "decision_reason": decision["reason"],

            "group_analysis": group_result,

            "ranking": {

                "best_score": best_score,

                "second_best_score": second_score,

                "score_margin": score_margin,

                "score_type": "heuristic_not_probability"
            },

            "candidates": ranked_candidates
        })

    return final_features


# ============================================================
# SUMMARY
# ============================================================

def build_summary(features):

    summary = {

        "total_drawing_features": len(features),

        "supported_candidate_groups": 0,

        "single_supported_candidates": 0,

        "leading_candidates": 0,

        "ambiguous_features": 0,

        "weak_features": 0,

        "unmatched_features": 0
    }

    decision_keys = {

        "supported_candidate_group":
            "supported_candidate_groups",

        "single_supported_candidate":
            "single_supported_candidates",

        "leading_candidate":
            "leading_candidates",

        "ambiguous":
            "ambiguous_features",

        "weak_candidate":
            "weak_features",

        "unmatched":
            "unmatched_features"
    }

    for feature in features:

        decision = feature["decision"]

        key = decision_keys.get(decision)

        if key:
            summary[key] += 1

    return summary


# ============================================================
# EXECUTION
# ============================================================

def main():

    print("\nFINAL 2D-3D CORRESPONDENCE ENGINE")

    print("\n[1/4] Loading context reasoning results...")

    context_data = load_json(INPUT_CONTEXT)

    print("[2/4] Ranking correspondence candidates...")

    final_features = run_correspondence(
        context_data
    )

    print("[3/4] Building final mapping report...")

    summary = build_summary(final_features)

    output_data = {

        "project": "Context-Aware CAD Mapping",

        "module": "Final Correspondence Engine",

        "status": "completed",

        "method": (
            "Context-aware candidate ranking with "
            "ambiguity and group preservation."
        ),

        "score_interpretation": (
            "All scores are heuristic support scores, "
            "not calibrated probabilities."
        ),

        "unit_status": (
            "STEP units remain unverified. "
            "Dimensional comparison is not performed."
        ),

        "summary": summary,

        "spatial_groups": context_data.get(
            "spatial_groups", {}
        ),

        "correspondences": final_features,

        "method_notes": [

            "All candidate alternatives are preserved.",

            "Supported groups require quantity and "
            "spatial symmetry agreement.",

            "A leading candidate is not a confirmed match.",

            "Ambiguous candidates are not arbitrarily selected.",

            "Multiple 2D annotations may reference overlapping "
            "3D geometry.",

            "No dimensional comparison is performed while "
            "STEP units remain unverified."
        ]
    }

    save_json(
        output_data,
        OUTPUT_FILE
    )

    print("[4/4] Correspondence analysis completed.")

    print("\nCORRESPONDENCE SUMMARY")

    for key, value in summary.items():

        print(
            f"{key.replace('_', ' ').title():35}: {value}"
        )

    print("\nFEATURE DECISIONS")

    for feature in final_features:

        print(
            f"{feature['drawing_feature_id']} | "
            f"{feature['drawing_feature_type']} | "
            f"{feature['decision']}"
        )

        for candidate in feature["candidates"]:

            print(
                f"    -> {candidate['cad_feature_id']} | "
                f"Score: {candidate['context_score']:.3f}"
            )

    print("\nSaved output:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
