"""Model definitions: MLP baseline, custom CNN, and transfer-learned ResNet18."""
import torch
import torch.nn as nn
import torchvision


class MLPBaseline(nn.Module):
    """Slide baseline: Flatten -> Dense(64, ReLU) -> Softmax (softmax is inside the loss)."""

    def __init__(self, num_classes=10, hidden=64, in_shape=(3, 64, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_shape[0] * in_shape[1] * in_shape[2], hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def conv_block(cin, cout, p_drop):
    """Conv-BN-ReLU x2, then max-pool and (optional) spatial dropout."""
    layers = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if p_drop > 0:
        layers.append(nn.Dropout2d(p_drop))
    return nn.Sequential(*layers)


class EuroCNN(nn.Module):
    """Compact VGG-style CNN built for CPU training.

    Stem: 3x3 conv, stride 2 (64x64 -> 32x32) - cuts compute ~4x with little accuracy cost on
    64x64 satellite tiles. Then three Conv-BN-ReLU(x2)-MaxPool blocks (w, 2w, 4w filters),
    global average pooling and a dense head. Global pooling keeps the parameter count small
    (fewer weights -> less overfitting). `dropout` sets the spatial dropout in the blocks
    (dropout/3) and the dense-head dropout.
    """

    def __init__(self, num_classes=10, dropout=0.3, width=16):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            conv_block(w, w, dropout / 3),
            conv_block(w, w * 2, dropout / 3),
            conv_block(w * 2, w * 4, dropout / 3),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(w * 4, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


def resnet18_transfer(num_classes=10, dropout=0.3, pretrained=True):
    """ImageNet-pretrained ResNet18 with a new dropout + linear classifier head."""
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    return m


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
