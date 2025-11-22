import torch 
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out)

        return out

class ResNetAdaptiveModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.in_channels = 64

        # Input: (b, 1, 48, 48)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3,
                              stride=1, padding=1, bias=False) # (64, 48, 48)
        self.bn1 = nn.BatchNorm2d(64)

        # Residual layers
        self.layer1 = self._make_layer(64, 2, stride=1)   # (64, 48, 48)
        self.layer2 = self._make_layer(128, 2, stride=2)  # (128, 24, 24)
        self.layer3 = self._make_layer(256, 2, stride=2)  # (256, 12, 12)
        self.layer4 = self._make_layer(512, 2, stride=2)  # (512, 6, 6)

        # Adaptive pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))       # (512, 1, 1)
        self.fc = nn.Linear(512 * BasicBlock.expansion, 10)

        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None

        if stride != 1 or self.in_channels != out_channels * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * BasicBlock.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion),
            )

        layers = []
        layers.append(BasicBlock(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * BasicBlock.expansion

        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):  # tensor(b, 48*48)
        if x.dim() == 2:
            # Flattened input: (b, 48*48) -> reshape to (b, 1, 48, 48)
            batch_size = x.size(0)
            x = x.view(batch_size, 1, 48, 48)
        elif x.dim() == 3:
            # (b, 48, 48) -> add channel dimension
            x = x.unsqueeze(1)

        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x