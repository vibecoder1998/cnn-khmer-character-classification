import torch 
import torch.nn as nn

class LeNetAdaptiveModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding="same"), # (6, 48, 48)
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),   # (6, 24, 24)
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding="same"), # (16, 24, 24)
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),   # (16, 12, 12)
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding="same"), # (32, 12, 12)
            nn.ReLU(),
        )

        # Flatten 32 × 12 × 12 = 4608
        self.fc = nn.Sequential(
            nn.Linear(32 * 12 * 12, 120), # (4608, 120)
            nn.ReLU(),
            nn.Linear(120, 84),           # (120, 84)
            nn.ReLU(),
            nn.Linear(84, 10)             # (84, 10)
        )

    def forward(self, x):
        x = x.reshape(-1, 1, 48, 48)   # Input layer (1, 48, 48)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)                # FC layers
        return x