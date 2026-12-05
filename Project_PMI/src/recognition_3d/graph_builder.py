
# src/recognition_3d/graph_builder.py

import numpy as np
import torch

from torch_geometric.data import Data


SURFACE_TYPES = [
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "bspline",
    "other"
]


class GraphBuilder:

    def __init__(self):
        pass

    @staticmethod
    def encode_surface(surface_type):

        encoding = np.zeros(7, dtype=np.float32)

        if surface_type not in SURFACE_TYPES:
            surface_type = "other"

        index = SURFACE_TYPES.index(surface_type)

        encoding[index] = 1.0

        return encoding

    def build_node_features(self, face_data):

        node_features = []

        for face in face_data:

            surface_encoding = self.encode_surface(
                face["surface_type"]
            )

            area = face["area"]

            cx, cy, cz = face["centroid"]

            bbox = face["bbox"]

            geometric_features = np.array(
                [
                    area,
                    cx,
                    cy,
                    cz,
                    bbox["dx"],
                    bbox["dy"],
                    bbox["dz"]
                ],
                dtype=np.float32
            )

            feature_vector = np.concatenate(
                [
                    surface_encoding,
                    geometric_features
                ]
            )

            if feature_vector.shape[0] != 14:
                raise ValueError(
                    "Expected 14 features per face."
                )

            node_features.append(feature_vector)

        return np.asarray(
            node_features,
            dtype=np.float32
        )

    @staticmethod
    def build_edge_index(adjacency):

        edges = []

        for face_a, face_b in adjacency:

            # Bidirectional graph
            edges.append([face_a, face_b])
            edges.append([face_b, face_a])

        if not edges:
            return torch.empty(
                (2, 0),
                dtype=torch.long
            )

        return torch.tensor(
            edges,
            dtype=torch.long
        ).t().contiguous()

    def build_graph(self, face_data, adjacency):

        x = self.build_node_features(face_data)

        edge_index = self.build_edge_index(adjacency)

        graph = Data(
            x=torch.tensor(
                x,
                dtype=torch.float32
            ),
            edge_index=edge_index
        )

        return graph
