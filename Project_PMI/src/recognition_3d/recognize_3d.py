
# src/recognition_3d/recognize_3d.py

import json
from pathlib import Path
from datetime import datetime

from .step_processor import STEPProcessor
from .graph_builder import GraphBuilder
from .gnn_inference import GCNInference


class Recognize3D:

    def __init__(
        self,
        step_path,
        checkpoint_path,
        output_dir,
        device="cpu"
    ):

        self.step_path = Path(step_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.processor = STEPProcessor(
            self.step_path
        )

        self.graph_builder = GraphBuilder()

        self.inference = GCNInference(
            self.checkpoint_path,
            device=device
        )

    def run(self):

        print("\nStarting 3D recognition...")

        # 1. STEP processing
        processed = self.processor.process()

        face_data = processed["face_data"]
        adjacency = processed["adjacency"]

        print("STEP processing completed.")

        # 2. Graph construction
        graph = self.graph_builder.build_graph(
            face_data,
            adjacency
        )

        print("Face graph constructed.")

        # 3. GCN inference
        results = self.inference.predict(
            graph.x,
            graph.edge_index
        )

        print("GCN inference completed.")

        # 4. Prepare face-level predictions
        recognized_faces = []

        for i, face in enumerate(face_data):

            predicted_class = int(
                results["predictions"][i]
            )

            confidence = float(
                results["confidence"][i]
            )

            class_probabilities = [
                float(value)
                for value in results["probabilities"][i]
            ]

            raw_class = self.inference.model_to_raw.get(
                predicted_class,
                predicted_class
            )

            recognized_faces.append({

                "face_id": face["face_id"],

                "surface_type": face["surface_type"],

                "predicted_class_id": predicted_class,

                "raw_class_id": int(raw_class),

                "predicted_class_name": (
                    f"class_{raw_class}"
                ),

                "confidence": confidence,

                "class_probabilities": class_probabilities,

                "geometry": {
                    "area": face["area"],
                    "centroid": face["centroid"],
                    "bounding_box": face["bbox"]
                }

            })

        # 5. Prepare graph metadata
        graph_data = {
            "num_nodes": int(graph.num_nodes),
            "num_edges": int(graph.edge_index.shape[1]),
            "node_feature_dim": int(graph.x.shape[1]),
            "node_features": graph.x.tolist(),
            "edge_index": graph.edge_index.tolist(),
            "face_adjacency": [
                list(edge) for edge in adjacency
            ]
        }

        graph_path = (
            self.output_dir / "feature_graph.json"
        )

        with open(graph_path, "w") as file:
            json.dump(
                graph_data,
                file,
                indent=4
            )

        # 6. Prepare recognition JSON
        recognition_data = {

            "project": "Project_PMI",

            "source_step": self.step_path.name,

            "model": {
                "architecture": "FaceGCN",
                "input_dim": 14,
                "hidden_dim": 96,
                "num_classes": 16,
                "dropout": 0.1
            },

            "processing_timestamp": (
                datetime.now().isoformat()
            ),

            "statistics": {
                "total_faces": len(face_data),
                "total_adjacencies": len(adjacency),
                "recognized_faces": len(recognized_faces)
            },

            "feature_schema": self.inference.feature_schema,

            "faces": recognized_faces

        }

        output_path = (
            self.output_dir / "3d_recognition.json"
        )

        with open(output_path, "w") as file:
            json.dump(
                recognition_data,
                file,
                indent=4
            )

        print("\n3D recognition completed.")

        print("Total faces:", len(face_data))
        print("Total adjacencies:", len(adjacency))

        print("Recognition JSON:", output_path)
        print("Graph JSON:", graph_path)

        return recognition_data


if __name__ == "__main__":

    from src.common.config import (
        CHECKPOINT_PATH,
        OUTPUT_3D,
        DEVICE
    )

    step_file = (
        "datasets/models_3d/wall bracket 3D.STEP"
    )

    recognizer = Recognize3D(
        step_path=step_file,
        checkpoint_path=CHECKPOINT_PATH,
        output_dir=OUTPUT_3D,
        device=DEVICE
    )

    recognizer.run()
