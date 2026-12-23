# common.py — everything that is NOT architecture and NOT hyperparameters.
#
# Shared by every stage of the tutorial (attention_model.py, transformer.py,
# gpt.py, micro_attention_model.py, ...), so each experiment file contains
# ONLY its model and its own configuration.
#
#   Config                  dataclass holding block_size / batch_size / steps / lr
#   CharDataset             char-level tokenizer + train/val split for a string
#   load_tinyshakespeare()  the default corpus
#   get_batch()             random (x, y) windows
#   estimate_loss()         averaged train/val loss
#   train()                 the loop that never changes
#   generate()              autoregressive sampling
#   print_parameters()      parameter inventory
import os
import sys
import urllib.request
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# configuration: owned by each experiment file
# --------------------------------------------------------------------------
@dataclass
class Config:
    block_size: int
    batch_size: int
    max_steps: int
    lr: float
    eval_interval: int = 250
    eval_iters: int = 20


# --------------------------------------------------------------------------
# data + character-level tokenizer
# --------------------------------------------------------------------------
class CharDataset:
    """Character-level tokenizer and train/val split for a given string."""

    def __init__(self, text, name="dataset"):
        self.text = text
        self.name = name
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.ids = torch.tensor(
            [self.stoi[c] for c in text], dtype=torch.long
        )
        n = int(0.9 * len(self.ids))
        self.train, self.val = self.ids[:n], self.ids[n:]

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)
TINY_SHAKESPEARE_PATH = "data/tinyshakespeare.txt"


def load_tinyshakespeare(path=TINY_SHAKESPEARE_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    return CharDataset(open(path, encoding="utf-8").read(), name="tinyshakespeare")


# --------------------------------------------------------------------------
# batching
# --------------------------------------------------------------------------
def get_batch(ds, cfg, split):
    """A batch of (x, y) where y is x shifted one position left."""
    d = ds.train if split == "train" else ds.val
    ix = torch.randint(len(d) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([d[i : i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model, ds, cfg, iters=None):
    iters = cfg.eval_iters if iters is None else iters
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for i in range(iters):
            xb, yb = get_batch(ds, cfg, split)
            _, loss = model(xb, yb)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model, ds, cfg, verbose=True):
    """The loop that never changes: forward -> zero -> backward -> step."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for step in range(cfg.max_steps):
        if verbose and (step % cfg.eval_interval == 0 or step == cfg.max_steps - 1):
            e = estimate_loss(model, ds, cfg)
            print(f"step {step:5d} | train {e['train']:.4f} | val {e['val']:.4f}")

        xb, yb = get_batch(ds, cfg, "train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return optimizer


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
@torch.no_grad()
def generate(model, ds, cfg, prompt="\n", n_tokens=300, temperature=1.0,
             verbose=False):
    """Autoregressive sampling, sliding a window of block_size tokens.

    `verbose=True` prints the intermediate tensors of every step -- useful for
    watching one token at a time, unreadable for long generations.
    """
    model.eval()
    if verbose:
        print("generate, prompt = ", prompt)
    idx = torch.tensor([ds.encode(prompt)], dtype=torch.long, device=device)
    if verbose:
        print("idx =", idx)
    for _ in range(n_tokens):
        idx_cond = idx[:, -cfg.block_size :]      # never exceed the context
        if verbose:
            print("idx_cond =", idx_cond)
        logits, _ = model(idx_cond)
        if verbose:
            print("logits =", logits)
        logits = logits[:, -1, :] / temperature   # last position only
        if verbose:
            print("logits (last one, after temperature) =", logits)
        probs = F.softmax(logits, dim=-1)
        if verbose:
            print("probs =", probs)
        idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        if verbose:
            print("idx =", idx)
    return ds.decode(idx[0].tolist())


# --------------------------------------------------------------------------
# introspection: what is in the model, and where
# --------------------------------------------------------------------------
PARAM_NOTES = {
    "token_embedding.weight":    "one vector per character   (vocab -> n_embd)",
    "position_embedding.weight": "one vector per position    (block_size -> n_embd)",
    "head.key.weight":           "K: what a token ADVERTISES for matching",
    "head.query.weight":         "Q: what a token is LOOKING FOR",
    "head.value.weight":         "V: what a token HANDS BACK when selected",
    "mlp.fc1.weight":            "expand    n_embd -> 4*n_embd",
    "mlp.fc1.bias":              "expand    bias",
    "mlp.fc2.weight":            "contract  4*n_embd -> n_embd",
    "mlp.fc2.bias":              "contract  bias",
    "lm_head.weight":            "scores    n_embd -> vocab_size",
    "lm_head.bias":              "per-character score offset",
}


def _describe_module(m):
    """Short, readable summary of a leaf module's shape."""
    if isinstance(m, nn.Embedding):
        return f"Embedding({m.num_embeddings}, {m.embedding_dim})"
    if isinstance(m, nn.Linear):
        b = "bias" if m.bias is not None else "no bias"
        return f"Linear({m.in_features}, {m.out_features}, {b})"
    if isinstance(m, nn.ModuleList):
        return f"ModuleList[{len(m)}]"
    if isinstance(m, nn.Sequential):
        return f"Sequential[{len(m)}]"
    return m.__class__.__name__


def _excerpt(t, rows=3, cols=6):
    """A small, readable corner of a tensor, with ellipses."""
    if t.dim() == 1:
        n = min(cols, t.numel())
        vals = ", ".join(f"{v:+.4f}" for v in t[:n].tolist())
        tail = f", …, {t[-1].item():+.4f}  (n={t.numel()})" if t.numel() > n else ""
        return f"[{vals}{tail}]"
    r, c = min(rows, t.shape[0]), min(cols, t.shape[1])
    lines = []
    for i in range(r):
        vals = ", ".join(f"{v:+.4f}" for v in t[i, :c].tolist())
        lines.append(f"[{vals}{', …' if t.shape[1] > c else ''}]")
    if t.shape[0] > r:
        lines.append("⋮")
    return "\n".join(lines)


def print_parameters(model, notes=None, show_values=False, rows=3, cols=6):
    """Pretty-print every parameter, grouped by the module that owns it.

    Works for any nn.Module, so it survives adding MLP / LayerNorm / stacking.

    model        any nn.Module
    notes        dict full-name -> description (defaults to PARAM_NOTES)
    show_values  also print a small excerpt + summary statistics
    rows, cols   size of that excerpt
    """
    notes = PARAM_NOTES if notes is None else notes
    params = list(model.named_parameters())
    total = sum(p.numel() for _, p in params)
    trainable = sum(p.numel() for _, p in params if p.requires_grad)

    title = f"{model.__class__.__name__}  —  {total:,} parameters"
    if trainable != total:
        title += f"  ({trainable:,} trainable, {total - trainable:,} frozen)"
    print(title)
    print("═" * 104)

    width = max((len(n) for n, _ in params), default=10)

    for mod_name, mod in model.named_modules():
        own = list(mod.named_parameters(recurse=False))
        if not own:
            continue
        label = mod_name or model.__class__.__name__
        print(f"{label}   ({_describe_module(mod)})")
        for p_name, p in own:
            full = f"{mod_name}.{p_name}" if mod_name else p_name
            shape = "(" + ", ".join(str(s) for s in p.shape) + ")"
            note = notes.get(full, "").ljust(48)
            pct = f"{100.0 * p.numel() / total:5.1f}%" if total else "  0.0%"
            flag = "" if p.requires_grad else "  [frozen]"
            print(f"  {full:<{width}}  {shape:<12}  {p.numel():>8,}  {pct}  {note}{flag}".rstrip())
            if show_values:
                pf = p.detach().float()
                for line in _excerpt(pf, rows, cols).splitlines():
                    print(f"      {line}")
                if pf.numel() > 1:
                    print(
                        f"      min {pf.min():+.4f}  max {pf.max():+.4f}"
                        f"  mean {pf.mean():+.4f}  std {pf.std():+.4f}"
                    )
        print()

    print("═" * 104)
    print(f"  {'TOTAL':<{width}}  {'':<12}  {total:>8,}  100.0%")

    groups = {}
    for name, p in params:
        groups[name.split(".")[0]] = groups.get(name.split(".")[0], 0) + p.numel()
    print()
    print("by component:")
    gwidth = max((len(k) for k in groups), default=10)
    for k, v in groups.items():
        bar = "█" * max(1, round(40 * v / total)) if total else ""
        print(f"  {k:<{gwidth}}  {v:>8,}  {100.0 * v / total:5.1f}%  {bar}")

    assert sum(groups.values()) == total
    return total


# --------------------------------------------------------------------------
# small conveniences for the experiment files' __main__ blocks
# --------------------------------------------------------------------------
def print_setup(ds, cfg, **extra):
    """One-line header: device, corpus shape and the config in use."""
    bits = [
        f"device={device}",
        f"corpus={ds.name}",
        f"vocab_size={ds.vocab_size}",
    ]
    bits += [f"{k}={v}" for k, v in vars(cfg).items()]
    bits += [f"{k}={v}" for k, v in extra.items()]
    print("  ".join(bits))


def values_from_argv():
    """True if the script was run with -v / --values."""
    return "-v" in sys.argv or "--values" in sys.argv
