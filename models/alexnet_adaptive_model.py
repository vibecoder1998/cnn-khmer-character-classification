import torch 
import torch.nn as nn

class AlexNetAdaptiveModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2), # (64, 48, 48)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),     # (64, 24, 24)

            nn.Conv2d(64, 192, kernel_size=5, padding=2),         # (192, 24, 24)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),     # (192, 12, 12)

            nn.Conv2d(192, 384, kernel_size=3, padding=1),        # (384, 12, 12)
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),        # (256, 12, 12)
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),        # (256, 12, 12)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),     # (256, 6, 6)
        )

        self.flatten_dim = 256 * 6 * 6

        self.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(self.flatten_dim, 4096),
            nn.ReLU(inplace=True),

            nn.Dropout(p=0.5),
            nn.Linear(4096, 2048),
            nn.ReLU(inplace=True),

            nn.Linear(2048, 10),
        )

    def forward(self, x): # tensor(b, 48*48)
        x = x.reshape(-1, 1, 48, 48)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x