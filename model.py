"""CNN (Table 2) -> Bi-LSTM -> soft attention -> fusion -> softmax head (SVM fitted afterwards)."""
import torch
from torch import nn

from .features import ENV_NAMES, N_ACOUSTIC, PHYSIO_NAMES


def conv(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class AcousticCNN(nn.Module):
    """Input (N,1,128,128). Strides reproduce the output shapes listed in Table 2."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(1, 32), conv(32, 64, (1, 2)), nn.MaxPool2d(2),
            conv(64, 128), conv(128, 256, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class AsthmaNet(nn.Module):
    def __init__(self, cfg, n_classes=3):
        super().__init__()
        h, d = cfg["lstm_hidden"], cfg["embed_dim"]
        self.cnn = AcousticCNN()
        self.physio = nn.Sequential(
            nn.Conv1d(2 * len(PHYSIO_NAMES), 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU())
        self.proj = nn.Linear(256 + N_ACOUSTIC + 64, 256)
        self.lstm = nn.LSTM(256, h, cfg["lstm_layers"], batch_first=True,
                            bidirectional=True, dropout=cfg["dropout"])
        self.att_w = nn.Linear(2 * h, cfg["attention_dim"])
        self.att_v = nn.Linear(cfg["attention_dim"], 1, bias=False)
        self.fuse = nn.Sequential(nn.Linear(2 * h + 2 * len(ENV_NAMES), d), nn.ReLU(),
                                  nn.Dropout(cfg["dropout"]))
        self.head = nn.Linear(d, n_classes)

    def forward(self, mel, hand, physio, env, mask):
        b, t = mask.shape
        a = self.cnn(mel.reshape(b * t, 1, *mel.shape[2:])).reshape(b, t, -1)
        p = self.physio(physio.transpose(1, 2)).transpose(1, 2)
        x = torch.relu(self.proj(torch.cat([a, hand, p], dim=-1)))
        h, _ = self.lstm(x)
        e = self.att_v(torch.tanh(self.att_w(h))).squeeze(-1)        # Eq. 16
        alpha = torch.softmax(e.masked_fill(~mask, -1e9), dim=1)     # Eq. 17
        z = (alpha.unsqueeze(-1) * h).sum(1)                         # Eq. 18
        m = mask.unsqueeze(-1).float()
        env_mean = (env * m).sum(1) / m.sum(1).clamp(min=1)
        embedding = self.fuse(torch.cat([z, env_mean], dim=1))
        return self.head(embedding), embedding, alpha
