import torch 
import torch.nn as nn

class VGGAdaptiveModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1), # (b, 64, 48, 48)
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), # (b, 64, 48, 48)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),      # (b, 64, 24, 24)

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (b, 128, 24, 24)
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), # (b, 128, 24, 24)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),       # (b, 128, 12, 12)

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1), # (b, 256, 12, 12)
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # (b, 256, 12, 12)
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # (b, 256, 12, 12)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),        # (b, 256, 6, 6)

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1), # (b, 512, 6, 6)
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # (b, 512, 6, 6)
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # (b, 512, 6, 6)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),        # (b, 512, 3, 3)

            # Block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # (b, 512, 3, 3)
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # (b, 512, 3, 3)
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # (b, 512, 3, 3)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),        # (b, 512, 1, 1)
        )

        # Flattened shape = 512 × 1 × 1 = 512
        self.fc = nn.Sequential(
            nn.Linear(512, 4096), # (512, 4096)
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(4096, 4096),# (4096, 4096)
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(4096, 10) # (4096, 10)
        )

    def forward(self, x): # Tensor (b, 48*48)
        if x.dim() == 2:
            x = x.view(x.size(0), 1, 48, 48) # Reshape to (b, 1, 48, 48)

        x = self.conv(x)          # (b, 512, 1, 1)
        x = torch.flatten(x, 1)   # (b, 512)
        x = self.fc(x)            # (b, 10)
        return x