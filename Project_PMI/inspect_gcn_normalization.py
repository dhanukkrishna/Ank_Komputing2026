
import torch
from pathlib import Path

CHECKPOINT_PATH = Path("models/gcn_mfcad.pt")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

x_mean = checkpoint["x_mean"]
x_std = checkpoint["x_std"]

print("\nCHECKPOINT NORMALIZATION INVESTIGATION")
print("=" * 65)

print("\nMean:")
print(x_mean)

print("\nStandard deviation:")
print(x_std)

print("\nShapes:")
print("Mean:", x_mean.shape)
print("Std:", x_std.shape)

print("\nZero standard deviation indices:")
print(torch.where(x_std == 0)[0].tolist())

print("\nNear-zero standard deviation indices:")
print(torch.where(x_std < 1e-6)[0].tolist())

print("\nCheckpoint configuration:")
print(checkpoint["config"])

print("\nNormalization investigation completed.")
