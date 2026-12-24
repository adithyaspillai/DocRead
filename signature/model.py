import torch
import torch.nn as nn
import torch.nn.functional as F


def block(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)]


class SigNet(nn.Module):
    """Siamese CNN: both signatures go through the same network; similarity = scaled cosine."""

    def __init__(self, dim=256):
        super().__init__()
        self.cnn = nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128), *block(128, 256),
                                 nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(), nn.Dropout(0.3),
                                 nn.Linear(256 * 18, dim))
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.bias = nn.Parameter(torch.tensor(-5.0))

    def embed(self, x):
        return F.normalize(self.cnn(x), dim=-1)

    def forward(self, a, b):                      # logits; sigmoid -> P(same writer, genuine)
        return self.scale * (self.embed(a) * self.embed(b)).sum(-1) + self.bias
