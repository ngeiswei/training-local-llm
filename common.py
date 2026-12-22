# common.py — everything that is NOT architecture.
#
# Shared by every stage of the tutorial (attention_model.py, transformer.py,
# gpt.py, ...), so each stage file contains ONLY its model and the diff
# between two stages is purely architectural.
#
#   data + tokenizer        load_data()
#   batching                get_batch()
#   training loop           train(model)
#   evaluation              estimate_loss(model)
#   sampling                generate(model, ...)
#   introspection           print_parameters(model, ...)
import os
import sys
import urllib.request

import torch
import torch.nn as nn
from torch.nn import functional as F

# --------------------------------------------------------------------------
# configuration: data and training (architecture lives in the stage files)
# --------------------------------------------------------------------------
SEED = 1337
torch.manual_seed(SEED)

block_size = 32      # context length: how far back a token may look
batch_size = 64
max_steps = 3000
lr = 1e-3
eval_interval = 250
eval_iters = 20

device = "cuda" if torch.cuda.is_available() else "cpu"

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = "data/tinyshakespeare.txt"

# --------------------------------------------------------------------------
# data + character-level tokenizer
# --------------------------------------------------------------------------
os.makedirs("data", exist_ok=True)
if not os.path.exists(PATH):
    urllib.request.urlretrieve(URL, PATH)

text = open(PATH, encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
_n = int(0.9 * len(data))
train_data, val_data = data[:_n], data[_n:]


# --------------------------------------------------------------------------
# batching
# --------------------------------------------------------------------------
def get_batch(split):
    """A batch of (x, y) where y is x shifted one position left."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model, iters=None):
    iters = eval_iters if iters is None else iters
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for i in range(iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model, steps=None, learning_rate=None, verbose=True):
    """The loop that never changes: forward -> zero -> backward -> step."""
    steps = max_steps if steps is None else steps
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr if learning_rate is None else learning_rate)

    for step in range(steps):
        if verbose and (step % eval_interval == 0 or step == steps - 1):
            e = estimate_loss(model)
            print(f"step {step:5d} | train {e['train']:.4f} | val {e['val']:.4f}")

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return optimizer


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
@torch.no_grad()
def generate(model, prompt="\n", n_tokens=300, temperature=1.0):
    """Autoregressive sampling, sliding a window of block_size tokens."""
    model.eval()
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    for _ in range(n_tokens):
        idx_cond = idx[:, -block_size:]          # never exceed the context
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature  # last position only
        probs = F.softmax(logits, dim=-1)
        idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
    return decode(idx[0].tolist())


# --------------------------------------------------------------------------
# introspection: what is in the model, and where
# --------------------------------------------------------------------------
PARAM_NOTES = {
    "token_embedding.weight":    "one vector per character   (vocab -> n_embd)",
    "position_embedding.weight": "one vector per position    (block_size -> n_embd)",
    "head.key.weight":           "K: what a token ADVERTISES for matching",
    "head.query.weight":         "Q: what a token is LOOKING FOR",
    "head.value.weight":         "V: what a token HANDS BACK when selected",
    "final_head.key.weight":     "K: what a token ADVERTISES for matching",
    "final_head.query.weight":   "Q: what a token is LOOKING FOR",
    "final_head.value.weight":   "V: what a token HANDS BACK when selected",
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
# small conveniences for the stage files' __main__ blocks
# --------------------------------------------------------------------------
def print_setup(**extra):
    """One-line header: device, data shape, and any architecture params."""
    bits = [f"device={device}", f"vocab_size={vocab_size}", f"block_size={block_size}"]
    bits += [f"{k}={v}" for k, v in extra.items()]
    print("  ".join(bits))


def values_from_argv():
    """True if the script was run with -v / --values."""
    return "-v" in sys.argv or "--values" in sys.argv
