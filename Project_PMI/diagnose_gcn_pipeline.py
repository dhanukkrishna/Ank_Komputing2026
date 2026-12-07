
import torch
import numpy as np
from pathlib import Path
from collections import Counter

from src.recognition_3d.step_processor import STEPProcessor
from src.recognition_3d.graph_builder import GraphBuilder
from src.recognition_3d.gnn_inference import GCNInference


# --------------------------------------------------
# PATHS
# --------------------------------------------------

STEP_PATH = Path("datasets/models_3d/model.STEP")
CHECKPOINT_PATH = Path("models/gcn_mfcad.pt")

DEVICE = "cpu"

FEATURE_NAMES = [
    "surface_plane",
    "surface_cylinder",
    "surface_cone",
    "surface_sphere",
    "surface_torus",
    "surface_bspline",
    "surface_other",
    "area",
    "centroid_x",
    "centroid_y",
    "centroid_z",
    "bbox_dx",
    "bbox_dy",
    "bbox_dz"
]


def print_stats(name, values, feature_names=None):
    values = np.asarray(values)

    print(f"\n{name}")
    print("=" * 75)

    if values.ndim == 1:
        values = values.reshape(-1, 1)

    for i in range(values.shape[1]):
        column = values[:, i]

        label = (
            feature_names[i]
            if feature_names and i < len(feature_names)
            else f"Feature_{i}"
        )

        print(
            f"{label:18s} "
            f"min={column.min():12.5f} "
            f"max={column.max():12.5f} "
            f"mean={column.mean():12.5f} "
            f"std={column.std():12.5f}"
        )


def main():

    print("\nGCN PIPELINE DIAGNOSTIC")
    print("=" * 75)

    # --------------------------------------------------
    # 1. Load STEP and extract geometry
    # --------------------------------------------------

    print("\n[1] Processing STEP file")

    processor = STEPProcessor(STEP_PATH)
    processed = processor.process()

    face_data = processed["face_data"]
    adjacency = processed["adjacency"]

    print("Faces:", len(face_data))
    print("Adjacencies:", len(adjacency))

    surface_counts = Counter(
        face["surface_type"] for face in face_data
    )

    print("Surface distribution:", dict(surface_counts))

    # --------------------------------------------------
    # 2. Construct graph
    # --------------------------------------------------

    print("\n[2] Building graph")

    builder = GraphBuilder()

    graph = builder.build_graph(
        face_data,
        adjacency
    )

    x_raw = graph.x
    edge_index = graph.edge_index

    print("Node feature shape:", tuple(x_raw.shape))
    print("Edge index shape:", tuple(edge_index.shape))

    print_stats(
        "RAW INPUT FEATURES",
        x_raw.numpy(),
        FEATURE_NAMES
    )

    # --------------------------------------------------
    # 3. Load checkpoint
    # --------------------------------------------------

    print("\n[3] Loading checkpoint")

    inference = GCNInference(
        CHECKPOINT_PATH,
        device=DEVICE
    )

    print("Checkpoint config:")
    print(inference.config)

    print("\nCheckpoint feature schema:")
    print(
        inference.config.get("feature_schema")
    )

    print("\nCheckpoint normalization statistics:")

    x_mean = inference.x_mean.cpu().numpy().reshape(-1)
    x_std = inference.x_std.cpu().numpy().reshape(-1)

    for i, name in enumerate(FEATURE_NAMES):
        print(
            f"{name:18s} "
            f"mean={x_mean[i]:12.5f} "
            f"std={x_std[i]:12.5f}"
        )

    # --------------------------------------------------
    # 4. Normalize exactly as inference does
    # --------------------------------------------------

    print("\n[4] Normalizing input")

    x_normalized = inference.normalize_features(x_raw)

    print_stats(
        "NORMALIZED INPUT FEATURES",
        x_normalized.cpu().numpy(),
        FEATURE_NAMES
    )

    # --------------------------------------------------
    # 5. Obtain raw logits directly
    # --------------------------------------------------

    print("\n[5] Running model and inspecting logits")

    inference.model.eval()

    with torch.no_grad():

        logits = inference.model(
            x_normalized,
            edge_index
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predictions = probabilities.max(dim=1)

        top2_logits = torch.topk(
            logits,
            k=2,
            dim=1
        ).values

        margins = (
            top2_logits[:, 0] - top2_logits[:, 1]
        )

        entropy = -(
            probabilities *
            torch.log(probabilities.clamp_min(1e-12))
        ).sum(dim=1)

    logits_np = logits.cpu().numpy()
    probabilities_np = probabilities.cpu().numpy()

    print_stats("RAW LOGITS", logits_np)

    print("\nLogit distribution:")
    print("Minimum:", logits.min().item())
    print("Maximum:", logits.max().item())
    print("Mean:", logits.mean().item())
    print("Standard deviation:", logits.std().item())

    # --------------------------------------------------
    # 6. Prediction distribution
    # --------------------------------------------------

    print("\n[6] Prediction distribution")

    prediction_list = predictions.cpu().tolist()

    print("Predicted class counts:")
    print(dict(Counter(prediction_list)))

    print("\nConfidence:")
    print("Minimum:", confidence.min().item())
    print("Maximum:", confidence.max().item())
    print("Mean:", confidence.mean().item())
    print("Standard deviation:", confidence.std().item())

    print("\nTop-2 logit margin:")
    print("Minimum:", margins.min().item())
    print("Maximum:", margins.max().item())
    print("Mean:", margins.mean().item())

    print("\nPrediction entropy:")
    print("Minimum:", entropy.min().item())
    print("Maximum:", entropy.max().item())
    print("Mean:", entropy.mean().item())

    # --------------------------------------------------
    # 7. Average logits per class
    # --------------------------------------------------

    print("\n[7] Average logit per class")

    average_logits = logits.mean(dim=0)

    for class_id, value in enumerate(average_logits):
        print(
            f"Class {class_id:2d}: "
            f"{value.item():12.5f}"
        )

    # --------------------------------------------------
    # 8. Inspect first five faces
    # --------------------------------------------------

    print("\n[8] First five face predictions")

    for i in range(min(5, len(face_data))):

        print(f"\nFace ID: {face_data[i]['face_id']}")
        print("Surface:", face_data[i]["surface_type"])
        print("Predicted class:", predictions[i].item())
        print("Confidence:", confidence[i].item())
        print("Logits:", logits[i].cpu().tolist())
        print(
            "Probabilities:",
            probabilities[i].cpu().tolist()
        )

    print("\nDIAGNOSTIC COMPLETED")
    print("No project JSON or checkpoint files were modified.")


if __name__ == "__main__":
    main()

