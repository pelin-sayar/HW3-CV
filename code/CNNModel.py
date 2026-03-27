import torch.nn as nn


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        # Block 1: 1 -> 16 channels, 28x28 -> 14x14
        # Block 2: 16 -> 32 channels, 14x14 -> 7x7
        # Block 3: 32 -> 64 channels, 7x7 -> 3x3 (floor(7/2)=3)
        # FC: 64*3*3 -> 10 classes
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=5, padding=2),  # 1x28x28 -> 16x28x28
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x28x28 -> 16x14x14
            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 16x14x14 -> 32x14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x14x14 -> 32x7x7
            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 32x7x7 -> 64x7x7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x7x7 -> 64x3x3
        )

        self.classifier = nn.Linear(64 * 3 * 3, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # flatten: batch x 576
        x = self.classifier(x)
        return x
