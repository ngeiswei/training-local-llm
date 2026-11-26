#!/usr/bin/env python3
"""Watch the bigram embedding table morph from random to structure.

The table is a 65x65 matrix. Row i = "what follows character i".
We record it every N steps, then render each snapshot as a heatmap frame
and stitch the frames into a video.

Three stages, deliberately separate so you can re-render without retraining:

    python viz_table.py record    # train, save snapshots  -> viz/table_history.npz
    python viz_table.py render    # npz -> viz/frames/*.png
    python viz_table.py encode    # frames -> viz/table.mp4
    python viz_table.py sheet     # npz -> viz/contact_sheet.png  (one glance)
    python viz_table.py all       # record + render + encode + sheet

Requires: numpy (already installed), matplotlib (pip install matplotlib),
ffmpeg (already on your system).
"""

import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
SEED = 1337
STEPS = 3000            # total training steps
LR = 1e-2
BLOCK_SIZE = 8          # the bigram's "context" (it ignores it)
BATCH_SIZE = 32
SNAPSHOT_EVERY = 20     # record the table every N steps -> 150 frames
OUT_DIR = "viz"
HISTORY = os.path.join(OUT_DIR, "table_history.npz")
FRAMES = os.path.join(OUT_DIR, "frames")
VIDEO = os.path.join(OUT_DIR, "table.mp4")
FPS = 15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TXT = "data/tinyshakespeare.txt"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def softmax(x):
    """Row-wise softmax on a numpy array."""
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def ema(x, alpha=0.15):
    """Exponential moving average, so the loss title is readable."""
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def tick_label(c):
    """Make whitespace visible on the axes."""
    if c == " ":
        return "␣"
    if c == "\n":
        return "⏎"
    return c


def load_data():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(TXT):
        urllib.request.urlretrieve(URL, TXT)
    text = open(TXT, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return text, chars, stoi, data[:n], data[n:]


class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        return logits, F.cross_entropy(logits.view(B * T, C), targets.view(B * T))


# ---------------------------------------------------------------------------
# stage 1: train and record the table
# ---------------------------------------------------------------------------
def record():
    torch.manual_seed(SEED)
    text, chars, stoi, train_data, val_data = load_data()
    V = len(chars)

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([d[i : i + BLOCK_SIZE] for i in ix])
        y = torch.stack([d[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
        return x.to(DEVICE), y.to(DEVICE)

    model = Bigram(V).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    snapshots, steps, losses = [], [], []

    def snap(step):
        snapshots.append(model.table.weight.detach().cpu().numpy().copy())
        steps.append(step)
        with torch.no_grad():
            xb, yb = get_batch("train")
            _, loss = model(xb, yb)
        losses.append(loss.item())

    snap(0)  # the random starting point
    for step in range(1, STEPS + 1):
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % SNAPSHOT_EVERY == 0:
            snap(step)
            print(f"step {step:5d}  loss {loss.item():.4f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(
        HISTORY,
        weights=np.stack(snapshots),
        steps=np.array(steps),
        losses=np.array(losses),
        chars=np.array(chars),
    )
    print(f"\n{len(snapshots)} snapshots -> {HISTORY}")
    print(f"final train loss: {losses[-1]:.4f}")


# ---------------------------------------------------------------------------
# stage 2: render frames
# ---------------------------------------------------------------------------
def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(HISTORY, allow_pickle=True)
    W, steps, losses, chars = d["weights"], d["steps"], d["losses"], d["chars"]
    V = W.shape[1]
    smooth = ema(losses)
    labels = [tick_label(c) for c in chars]
    q = list(chars).index("q")

    # One fixed colour scale for every frame, so the change is honest.
    # If we rescaled per frame, "growth" and "recolouring" would be confused.
    vmax = max(float(np.percentile(np.abs(W[-1]), 99)), 1.0)

    os.makedirs(FRAMES, exist_ok=True)
    for f in range(len(W)):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=120)

        panels = [
            (axes[0], W[f], "logits  (raw table values)",
             dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)),
            (axes[1], softmax(W[f]), "softmax  (row = P(next | prev))",
             dict(cmap="viridis", vmin=0.0, vmax=1.0)),
        ]
        for ax, M, title, kw in panels:
            im = ax.imshow(M, **kw)
            ax.set_xticks(range(V))
            ax.set_yticks(range(V))
            ax.set_xticklabels(labels, fontsize=4.2, rotation=90)
            ax.set_yticklabels(labels, fontsize=4.2)
            ax.set_title(title, fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # a human-readable progress line: what does the model think follows 'q'?
        p = softmax(W[f])[q]
        top = int(p.argmax())
        fig.suptitle(
            f"step {steps[f]:5d}   |   train loss {smooth[f]:.4f}"
            f"   |   after 'q' -> {tick_label(chars[top])!r}  p={p[top]:.2f}",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(FRAMES, f"frame_{f:04d}.png"))
        plt.close(fig)
        if f % 25 == 0:
            print(f"rendered {f}/{len(W)}")

    print(f"frames -> {FRAMES}")


# ---------------------------------------------------------------------------
# stage 3: encode
# ---------------------------------------------------------------------------
def encode():
    cmd = (
        f'ffmpeg -y -loglevel error -framerate {FPS} '
        f'-i "{FRAMES}/frame_%04d.png" '
        f'-c:v libx264 -pix_fmt yuv420p '
        f'-vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" '
        f'"{VIDEO}"'
    )
    print(cmd)
    if os.system(cmd) != 0:
        sys.exit("ffmpeg failed")
    print(f"video -> {VIDEO}")

    # also a looping GIF, handy for sharing
    gif = os.path.join(OUT_DIR, "table.gif")
    os.system(
        f'ffmpeg -y -loglevel error -i "{VIDEO}" '
        f'-vf "fps=12,scale=900:-1:flags=lanczos" "{gif}"'
    )
    print(f"gif   -> {gif}")


# ---------------------------------------------------------------------------
# bonus: a single contact sheet, twelve moments in one image
# ---------------------------------------------------------------------------
def sheet():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(HISTORY, allow_pickle=True)
    W, steps, losses, chars = d["weights"], d["steps"], d["losses"], d["chars"]
    smooth = ema(losses)
    q = list(chars).index("q")

    idx = np.linspace(0, len(W) - 1, 12).astype(int)
    fig, axes = plt.subplots(2, 6, figsize=(17, 5.8), dpi=130)
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(softmax(W[i]), cmap="viridis", vmin=0.0, vmax=1.0)
        p = softmax(W[i])[q]
        top = int(p.argmax())
        ax.set_title(
            f"step {steps[i]}\nloss {smooth[i]:.3f}\n'q'->{tick_label(chars[top])!r}",
            fontsize=7,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("bigram table over training: each row is P(next | prev)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "contact_sheet.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"contact sheet -> {out}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"device: {DEVICE}")
    if mode in ("record", "all"):
        record()
    if mode in ("render", "all"):
        render()
    if mode in ("encode", "all"):
        encode()
    if mode in ("sheet", "all"):
        sheet()
    if mode not in ("record", "render", "encode", "sheet", "all"):
        sys.exit(f"unknown mode {mode!r}")
