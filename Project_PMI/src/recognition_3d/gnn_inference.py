
# src/recognition_3d/gnn_inference.py

import torch
import torch.nn.functional as F

from pathlib import Path

from .gcn_model import FaceGCN


class GCNInference:

    def __init__(self, checkpoint_path, device="cpu"):

        self.device = torch.device(device)

        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"GCN checkpoint not found: {self.checkpoint_path}"
            )

        self.model = None
        self.x_mean = None
        self.x_std = None

        self.config = None
        self.feature_schema = None
        self.model_to_raw = None

        self._load_checkpoint()

    def _load_checkpoint(self):

        print("Loading GCN checkpoint...")

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device
            )

        if not isinstance(checkpoint, dict):
            raise ValueError(
                "Expected a checkpoint dictionary."
            )

        # Recover model configuration
        self.config = checkpoint.get("config", {})

        input_dim = self.config.get("input_dim", 14)
        hidden_dim = self.config.get("hidden_dim", 96)
        num_classes = self.config.get("num_classes", 16)
        dropout = self.config.get("dropout", 0.1)

        if input_dim != 14:
            raise ValueError(
                f"Expected 14 input features, got {input_dim}"
            )

        if num_classes != 16:
            raise ValueError(
                f"Expected 16 classes, got {num_classes}"
            )

        # Recover feature schema
        self.feature_schema = checkpoint.get(
            "feature_schema"
        )

        if self.feature_schema is not None:
            if len(self.feature_schema) != input_dim:
                raise ValueError(
                    "Checkpoint feature schema dimension mismatch."
                )

        # Recover normalization statistics
        self.x_mean = torch.as_tensor(
            checkpoint["x_mean"],
            dtype=torch.float32,
            device=self.device
        ).reshape(1, -1)

        self.x_std = torch.as_tensor(
            checkpoint["x_std"],
            dtype=torch.float32,
            device=self.device
        ).reshape(1, -1)

        if self.x_mean.shape[1] != input_dim:
            raise ValueError("Invalid x_mean dimension.")

        if self.x_std.shape[1] != input_dim:
            raise ValueError("Invalid x_std dimension.")

        # Prevent division by zero
        self.x_std = torch.where(
            self.x_std.abs() < 1e-8,
            torch.ones_like(self.x_std),
            self.x_std
        )

        # Recover state dictionary
        state_dict = checkpoint.get(
            "model_state_dict"
        )

        if state_dict is None:
            state_dict = checkpoint.get("state_dict")

        if state_dict is None:
            raise KeyError(
                "Checkpoint does not contain model_state_dict "
                "or state_dict."
            )

        # Remove common DataParallel prefix if present
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        # Initialize architecture
        self.model = FaceGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        ).to(self.device)

        # Strict loading detects architecture mismatches
        self.model.load_state_dict(
            state_dict,
            strict=True
        )

        self.model.eval()

        # Recover label mapping
        self.model_to_raw = checkpoint.get(
            "model_to_raw",
            {i: i for i in range(num_classes)}
        )

        print("GCN checkpoint loaded successfully.")
        print("Architecture:", self.config.get(
            "architecture", "FaceGCN"
        ))
        print("Input features:", input_dim)
        print("Hidden dimension:", hidden_dim)
        print("Output classes:", num_classes)
        print("Device:", self.device)

    def normalize_features(self, x):

        x = torch.as_tensor(
            x,
            dtype=torch.float32,
            device=self.device
        )

        if x.ndim != 2 or x.shape[1] != 14:
            raise ValueError(
                f"Expected [num_faces, 14], got {tuple(x.shape)}"
            )

        if not torch.isfinite(x).all():
            raise ValueError(
                "Input features contain NaN or infinite values."
            )

        return (x - self.x_mean) / self.x_std

    @torch.no_grad()
    def predict(self, x, edge_index):

        x = self.normalize_features(x)

        edge_index = torch.as_tensor(
            edge_index,
            dtype=torch.long,
            device=self.device
        )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape [2, num_edges]."
            )

        if edge_index.numel() > 0:
            if edge_index.min() < 0:
                raise ValueError("Negative edge index.")

            if edge_index.max() >= x.shape[0]:
                raise ValueError(
                    "Edge index references a nonexistent face."
                )

        logits = self.model(x, edge_index)

        probabilities = F.softmax(logits, dim=1)

        confidence, predicted_classes = torch.max(
            probabilities,
            dim=1
        )

        return {
            "predictions": predicted_classes.cpu().tolist(),
            "confidence": confidence.cpu().tolist(),
            "probabilities": probabilities.cpu().tolist()
        }
