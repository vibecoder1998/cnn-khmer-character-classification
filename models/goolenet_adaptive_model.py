import torch 
import torch.nn as nn

class Inception(nn.Module):
    def __init__(self, in_channels,
                 ch1x1,
                 ch3x3_reduce, ch3x3,
                 ch5x5_reduce, ch5x5,
                 pool_proj):
        super().__init__()

        # Branch 1: 1x1
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # Branch 2: 1x1 -> 3x3
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3x3_reduce, ch3x3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # Branch 3: 1x1 -> 3x3 maxpool -> 1x1
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(ch5x5_reduce, ch5x5, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # Branch 4: 3x3 maxpool -> 1x1
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim=1)

class GooLeNetAdaptiveModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 48→24
        )

        # Inception 1 (input=64 → output=256)
        self.inception1 = Inception(
            in_channels=64,
            ch1x1=64,
            ch3x3_reduce=96,
            ch3x3=128,
            ch5x5_reduce=16,
            ch5x5=32,
            pool_proj=32,
        )

        # MaxPool 24→12
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Inception 2 (input=256 → output=480)
        self.inception2 = Inception(
            in_channels=256,
            ch1x1=128,
            ch3x3_reduce=128,
            ch3x3=192,
            ch5x5_reduce=32,
            ch5x5=96,
            pool_proj=64,
        )

        # Global average pooling (12x12 → 1x1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully-connected head
        self.dropout1 = nn.Dropout(0.4)
        self.fc1 = nn.Linear(480, 100)
        self.dropout2 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        if x.dim() == 2:
           x = x.view(x.size(0), 1, 48, 48)
        x = self.stem(x)          # (1, 48, 48) → (64, 24, 24)
        x = self.inception1(x)    # (256, 24, 24)
        x = self.pool1(x)         # (256, 12, 12)
        x = self.inception2(x)    # (480, 12, 12)

        x = self.global_pool(x)   # (480, 1, 1)
        x = torch.flatten(x, 1)   # → 480

        x = self.dropout1(x)
        x = self.fc1(x)           # (480, 100)
        x = self.dropout2(x)
        x = self.fc2(x)           # (100, 10)

        return x