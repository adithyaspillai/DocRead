import torch.nn as nn
from common.charset import N_CLASSES


def conv(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    """CNN feature extractor -> BiLSTM -> CTC. Input (B,1,48,W) -> (B,W/4,N_CLASSES).
    Trained from scratch: no pretrained weights, no language model."""

    def __init__(self, n_classes=N_CLASSES, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            *conv(1, 64), nn.MaxPool2d(2, 2),                        # 24 x W/2
            *conv(64, 128), nn.MaxPool2d(2, 2),                      # 12 x W/4
            *conv(128, 256), *conv(256, 256), nn.MaxPool2d((2, 1)),  # 6
            *conv(256, 512), *conv(512, 512), nn.MaxPool2d((2, 1)),  # 3
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, (3, 1)), nn.BatchNorm2d(512), nn.ReLU(inplace=True),  # 1
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.25)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)   # (B,T,512)
        f, _ = self.rnn(f)
        return self.fc(f)                              # logits (B,T,C)
