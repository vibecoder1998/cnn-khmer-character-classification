import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config.config import (
    NUM_EPOCHS,
    LEARNING_RATE,
)

from models.alexnet_adaptive_model import AlexNetAdaptiveModel
from models.goolenet_adaptive_model import GooLeNetAdaptiveModel
from models.lenet_adaptive_model import LeNetAdaptiveModel
from models.resnet_adaptive_model import ResNetAdaptiveModel
from models.vgg_adaptive_model import VGGAdaptiveModel

from training.evaluate import evaluate_model
from training.utils import get_device


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    num_epochs: int,
    lr: float,
):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        if val_loader is not None:
            val_acc = evaluate_model(model, val_loader, device)
            print(
                f"Epoch [{epoch}/{num_epochs}] "
                f"Loss: {epoch_loss:.4f}  Val Acc: {val_acc:.4f}"
            )
        else:
            print(f"Epoch [{epoch}/{num_epochs}] Loss: {epoch_loss:.4f}")

    return model

def train_all(train_loader, test_loader):
    trained_models = {}
    models = {
      'LeNet': LeNetAdaptiveModel(),
      'AlexNet': AlexNetAdaptiveModel(),
      'VGG': VGGAdaptiveModel(),
      'GooLeNet': GooLeNetAdaptiveModel(),
      'ResNet': ResNetAdaptiveModel()
    }
    device = get_device()

    for name, model in models.items():
        print("Training model:", name)
        model = model.to(device)
        trained = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,  # or None if you have a separate val set
            device=device,
            num_epochs=NUM_EPOCHS,
            lr=LEARNING_RATE,
        )
        trained_models[name] = trained