import torch


class GNNInference:

    def __init__(self, model, checkpoint_path, device=None):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = model.to(self.device)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        # Support common checkpoint conventions.
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)

        self.model.eval()

        print("GNN checkpoint loaded")
        print("Device:", self.device)

    @torch.no_grad()
    def predict(self, graph):

        graph = graph.to(self.device)

        logits = self.model(graph)

        probabilities = torch.softmax(logits, dim=-1)

        predicted_classes = probabilities.argmax(dim=-1)

        confidence = probabilities.max(dim=-1).values

        return {
            "predictions": predicted_classes.cpu().tolist(),
            "confidence": confidence.cpu().tolist(),
            "probabilities": probabilities.cpu().tolist()
        }