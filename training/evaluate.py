import torch
from torch.utils.data import DataLoader
import torch.nn as nn


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        outputs = model(x)
        _, preds = torch.max(outputs, dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)

    acc = correct / total if total > 0 else 0.0
    return acc

def evaluate_all(trained_models, test_loader, device):
    for name, model in trained_models.items():
        test_acc = evaluate_model(model, test_loader, device)
        print(f"Final Test Accuracy: {test_acc:.4f}")