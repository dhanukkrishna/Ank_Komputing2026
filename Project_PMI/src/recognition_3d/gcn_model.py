
# src/recognition_3d/gcn_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv


class FaceGCN(nn.Module):
    """
    Face-level Graph Convolutional Network.

    Architecture:
        Input:       14 features
        GCNConv 1:   14 -> 96
        GCNConv 2:   96 -> 96
        Classifier:  96 -> 16
    """

    def __init__(
        self,
        input_dim=14,
        hidden_dim=96,
        num_classes=16,
        dropout=0.1
    ):
        super().__init__()

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.classifier = nn.Linear(
            hidden_dim,
            num_classes
        )

        self.dropout = dropout

    def forward(self, x, edge_index):

        # First graph convolution
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        # Dropout
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        # Second graph convolution
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # Face-level classification
        x = self.classifier(x)

        return x
