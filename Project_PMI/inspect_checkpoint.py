
import torch
from pathlib import Path

checkpoint_path = Path("models/gcn_mfcad.pt")

if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path.resolve()}")

# Only load a checkpoint you trust.
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

def inspect_value(name, value):
    print(f"\n{name}:")

    if isinstance(value, torch.Tensor):
        print("  Type:", type(value).__name__)
        print("  Shape:", tuple(value.shape))
        print("  Dtype:", value.dtype)

    elif isinstance(value, dict):
        print("  Keys:", list(value.keys()))

        for key, item in value.items():
            if key in ("state_dict", "model_state_dict", "model"):
                print(f"  {key}: [model weights omitted]")
            else:
                inspect_value(f"  {key}", item)

    else:
        print(" ", value)


print("=" * 55)
print("GCN CHECKPOINT DIAGNOSTIC")
print("=" * 55)

print("\nTop-level checkpoint type:", type(checkpoint).__name__)

if isinstance(checkpoint, dict):
    print("\nTop-level keys:", list(checkpoint.keys()))

    for key in [
        "config",
        "feature_schema",
        "model_to_raw",
        "class_to_idx",
        "idx_to_class",
        "class_names",
        "x_mean",
        "x_std",
        "input_dim",
        "num_classes",
        "epoch",
        "best_val_f1",
        "best_val_accuracy",
    ]:
        if key in checkpoint:
            inspect_value(key, checkpoint[key])

    # Check nested configuration if present.
    config = checkpoint.get("config", {})
    if isinstance(config, dict):
        print("\nCONFIGURATION SUMMARY")
        for key, value in config.items():
            print(f"{key}: {value}")

else:
    print("Checkpoint is not a dictionary.")

print("\n" + "=" * 55)
print("DIAGNOSTIC COMPLETE")
print("=" * 55)
