"""The nine competitors. Every network maps a window (batch, time, channels) to one number (life / 125)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """1-D convolution along time, shared by all sensors, then a sensor-mixing convolution and a dense layer,
    after Li, Ding, Sun 2018 (there: 4 layers of 10 filters of length 10, tanh, dropout 0.5, dense 100)."""

    def __init__(s, c_in, w, ch=10, k=10, layers=4, dropout=0.3, **_):
        super().__init__()
        s.w = w
        s.conv = nn.ModuleList(nn.Conv2d(1 if i == 0 else ch, ch, (1, k), padding=(0, k // 2)) for i in range(layers))
        s.last = nn.Conv2d(ch, 1, (1, 3), padding=(0, 1))
        s.drop, s.fc, s.out = nn.Dropout(dropout), nn.Linear(w * c_in, 100), nn.Linear(100, 1)
        for m in [*s.conv, s.last, s.fc]:
            nn.init.xavier_normal_(m.weight)
        s.to(memory_format=torch.channels_last)              # speed only

    def forward(s, x):
        x = x.transpose(1, 2)[:, None].contiguous(memory_format=torch.channels_last)     # batch, 1, sensor, time
        for c in s.conv:
            x = torch.tanh(c(x)[..., :s.w])
        x = torch.tanh(s.last(x)).flatten(1)
        return s.out(torch.tanh(s.fc(s.drop(x)))).squeeze(-1)


class LSTM(nn.Module):
    """Stacked LSTM and two small dense layers, after Zheng et al. 2017."""

    def __init__(s, c_in, w, hid=64, layers=2, dropout=0.1, **_):
        super().__init__()
        s.rnn = nn.LSTM(c_in, hid, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        s.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hid, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(s, x):
        return s.head(s.rnn(x)[0][:, -1]).squeeze(-1)


class CNNLSTM(nn.Module):
    """Convolution and pooling, then an LSTM, after Kong et al. 2019 (without their health indicator input)."""

    def __init__(s, c_in, w, ch=32, hid=64, k=5, dropout=0.1, **_):
        super().__init__()
        s.c = nn.Conv1d(c_in, ch, k, padding=k // 2)
        s.rnn = nn.LSTM(ch, hid, batch_first=True)
        s.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hid, 50), nn.ReLU(), nn.Linear(50, 1))

    def forward(s, x):
        x = F.max_pool1d(F.relu(s.c(x.transpose(1, 2))), 2)
        return s.head(s.rnn(x.transpose(1, 2))[0][:, -1]).squeeze(-1)


class TCN(nn.Module):
    """Causal dilated convolutions with residuals, after Bai, Kolter, Koltun 2018."""

    def __init__(s, c_in, w, ch=32, k=3, levels=4, dropout=0.1, **_):
        super().__init__()
        s.inp = nn.Conv1d(c_in, ch, 1)
        s.k, s.a, s.b = k, nn.ModuleList(), nn.ModuleList()
        for _i in range(levels):
            s.a.append(nn.Conv1d(ch, ch, k, dilation=2 ** _i))
            s.b.append(nn.Conv1d(ch, ch, k, dilation=2 ** _i))
        s.drop, s.out = nn.Dropout(dropout), nn.Linear(ch, 1)

    def forward(s, x):
        x = s.inp(x.transpose(1, 2))
        for i, (a, b) in enumerate(zip(s.a, s.b)):
            p = ((s.k - 1) * 2 ** i, 0)
            y = s.drop(F.relu(a(F.pad(x, p))))
            x = F.relu(x + s.drop(F.relu(b(F.pad(y, p)))))
        return s.out(x[:, :, -1]).squeeze(-1)


class _Block(nn.Module):
    def __init__(s, d, h, dropout):
        super().__init__()
        s.h, s.qkv, s.o = h, nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.n1, s.n2, s.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)
        s.f = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(s, x):
        B, W, d = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, W, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.drop(s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, W, d)))
        return x + s.drop(s.f(s.n2(x)))


class Transformer(nn.Module):
    """Small pre-norm Transformer encoder with learned positions, one token per cycle, mean and last token read out."""

    def __init__(s, c_in, w, d=32, heads=4, layers=2, dropout=0.1, **_):
        super().__init__()
        s.e, s.p = nn.Linear(c_in, d), nn.Parameter(torch.randn(1, w, d) * 0.02)
        s.b = nn.ModuleList(_Block(d, heads, dropout) for _i in range(layers))
        s.n, s.out = nn.LayerNorm(d), nn.Linear(2 * d, 1)

    def forward(s, x):
        x = s.e(x) + s.p
        for b in s.b:
            x = b(x)
        x = s.n(x)
        return s.out(torch.cat([x.mean(1), x[:, -1]], 1)).squeeze(-1)


class MLP(nn.Module):
    """Multilayer perceptron on window statistics (input: batch, features)."""

    def __init__(s, c_in, w, hid=128, layers=2, dropout=0.1, **_):
        super().__init__()
        m, i = [], c_in
        for _i in range(layers):
            m += [nn.Linear(i, hid), nn.ReLU(), nn.Dropout(dropout)]
            i = hid
        s.net = nn.Sequential(*m, nn.Linear(i, 1))

    def forward(s, x):
        return s.net(x).squeeze(-1)


# ---- Dual-Mixer: layers taken from https://github.com/fuen1590/PhmDeepLearningProjects, commit
# 727c020cabba2c6ae96e8f0e28f7f0121b292e81, models/RULPrediction/MLPMixer.py, MIT licence, (c) 2024 fuen1590
# (text of the licence in third_party/dual_mixer/LICENSE). Changes: no device argument, no contrastive base class.
class GatedAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())

    def forward(self, x):
        return self.encoder(x) * x


class DualMLPLayer(nn.Module):
    def __init__(self, window_size, hidden_dim, dropout):
        super().__init__()

        def block(n):
            return nn.Sequential(nn.Linear(n, n * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(n * 2, n), nn.Dropout(dropout))
        self.block1, self.block2 = block(window_size), block(hidden_dim)
        self.ln1, self.ln2 = nn.LayerNorm(window_size), nn.LayerNorm(hidden_dim)
        self.ln3, self.ln4 = nn.LayerNorm(window_size), nn.LayerNorm(hidden_dim)
        self.gat1, self.gat2 = GatedAttention(window_size), GatedAttention(hidden_dim)

    def forward(self, x1, x2):
        x1 = x1.transpose(-1, -2)
        x1 = self.ln1(self.block1(x1) + x1)
        x2 = self.ln2(self.block2(x2) + x2)
        x1 = self.ln3(x1 + self.gat2(x2).transpose(-1, -2))
        x2 = self.ln4(x2 + self.gat1(x1).transpose(-1, -2))
        return x1.transpose(-1, -2), x2


class DualMixer(nn.Module):
    """Dual-Mixer of Fu, Hu, Peng, Chu 2024 (RESS 251, 110398) without the contrastive loss term."""

    def __init__(self, c_in, w, hid=32, layers=6, dropout=0.0, **_):
        super().__init__()
        self.input_embedding = nn.Linear(c_in, hid)
        self.layers = nn.ModuleList(DualMLPLayer(w, hid, dropout) for _i in range(layers))
        self.out_gat1, self.out_gat2 = GatedAttention(w), GatedAttention(hid)
        self.output = nn.Linear(hid * w, 1)

    def forward(self, x):
        f1 = f2 = self.input_embedding(x)
        for m in self.layers:
            f1, f2 = m(f1, f2)
        f1 = self.out_gat1(f1.transpose(-1, -2)).transpose(-1, -2)
        return self.output(torch.flatten(f1 + self.out_gat2(f2), 1)).squeeze(-1)


NETS = {"cnn": CNN, "lstm": LSTM, "cnnlstm": CNNLSTM, "tcn": TCN, "transformer": Transformer, "mlp": MLP, "dualmixer": DualMixer}
MODELS = ["ridge", "gbm", "mlp", "cnn", "lstm", "cnnlstm", "tcn", "transformer", "dualmixer"]

# Search space: 5 configurations per model and data set. Configuration 0 is written by hand near the source paper,
# 1 to 4 are drawn once by draw_configs() with a fixed seed.
SPACE = {
    "cnn": dict(w=[30, 50], lr=[1e-3, 3e-3], wd=[1e-4, 1e-2], dropout=[0.1, 0.3, 0.5], ch=[8, 10, 16], k=[5, 10], layers=[3, 4]),
    "lstm": dict(w=[30, 50], lr=[1e-3, 3e-3, 1e-2], wd=[1e-4, 1e-2], dropout=[0.0, 0.1, 0.3], hid=[32, 64], layers=[1, 2]),
    "cnnlstm": dict(w=[30, 50], lr=[1e-3, 3e-3, 1e-2], wd=[1e-4, 1e-2], dropout=[0.0, 0.1, 0.3], ch=[32, 48], hid=[32, 64], k=[3, 5]),
    "tcn": dict(w=[30, 50], lr=[1e-3, 3e-3], wd=[1e-4, 1e-2], dropout=[0.0, 0.1, 0.3], ch=[24, 32], levels=[4]),
    "transformer": dict(w=[30, 50], lr=[1e-3, 3e-3], wd=[1e-4, 1e-2], dropout=[0.0, 0.1, 0.3], layers=[1, 2]),
    "dualmixer": dict(w=[30, 50], lr=[1e-3, 3e-3], wd=[1e-4, 1e-2], dropout=[0.0, 0.1], hid=[32], layers=[3, 6]),
    "mlp": dict(w=[30, 50], lr=[1e-3, 3e-3], wd=[1e-4, 1e-2], dropout=[0.0, 0.1, 0.3], hid=[64, 128, 256], layers=[2, 3]),
    "gbm": dict(w=[30, 50], trees=[200, 400], lr=[0.03, 0.06], leaves=[7, 15, 31], leaf=[50, 200], ff=[0.3, 0.6, 1.0], l2=[1.0, 10.0]),
    "ridge": dict(w=[30, 50], l2=[1.0, 10.0, 100.0, 1000.0, 10000.0]),
}
DEFAULT = {
    "cnn": dict(w=30, lr=1e-3, wd=1e-4, dropout=0.5, ch=10, k=10, layers=4),
    "lstm": dict(w=30, lr=3e-3, wd=1e-4, dropout=0.1, hid=64, layers=2),
    "cnnlstm": dict(w=30, lr=3e-3, wd=1e-4, dropout=0.1, ch=32, hid=64, k=5),
    "tcn": dict(w=30, lr=3e-3, wd=1e-4, dropout=0.1, ch=32, levels=4),
    "transformer": dict(w=30, lr=3e-3, wd=1e-4, dropout=0.1, layers=2),
    "dualmixer": dict(w=30, lr=1e-3, wd=1e-4, dropout=0.0, hid=32, layers=6),
    "mlp": dict(w=30, lr=3e-3, wd=1e-4, dropout=0.1, hid=128, layers=2),
    "gbm": dict(w=30, trees=400, lr=0.03, leaves=15, leaf=50, ff=0.6, l2=1.0),
    "ridge": dict(w=30, l2=10.0),
}


def draw_configs(model, n=5):
    import random
    r = random.Random("E-NETS " + model)
    out = [DEFAULT[model]]
    while len(out) < n:
        c = {k: r.choice(v) for k, v in SPACE[model].items()}
        if c not in out:
            out.append(c)
    return out
