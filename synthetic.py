# synthetic.py — toy corpora and measurements shared by the micro experiments.
#
# Two patterns, each with its OWN alphabet so their n-grams can never collide
# (a collision would make a task ambiguous for reasons unrelated to the model):
#
#   learnable   "<alphabet> repeated", e.g. "abcabc...", "abab...", "aaaa..."
#               Deterministic: the next char is fixed by the previous ones.
#
#   xor         payload pairs from {p,q} followed by a verdict, y iff EQUAL
#                   pp -> y     pq -> n     qp -> n     qq -> y
#               Only the verdict position is scored (the payload is random).
#
# The measurement that makes these experiments meaningful is
# `window_entropy_floor`: the empirical conditional entropy of the next char
# given only the last `block_size` tokens. That is the best ANY model could do
# with that window, so `model - floor` isolates what the ARCHITECTURE cannot
# express from what is simply not in the data.
import random
from collections import defaultdict

import torch
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"

LEARNABLE_POOL = "abcdef"   # learnable alphabet is LEARNABLE_POOL[:k]
XOR_PAYLOAD = "pq"
XOR_VERDICT = "yn"
ALL_SEGMENTS = ("learnable", "xor")


# --------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------
def build_corpus(segments=ALL_SEGMENTS, alphabet_size=3, n_cycles=80,
                 warmup=3, seed=1337):
    """Returns (text, segment_label_per_char, is_scored_target_per_char).

    `alphabet_size` sets the learnable pattern's period:
        1 -> "aaaa..."   2 -> "abab..."   3 -> "abcabc..."   4 -> "abcd..."

    Segments are interleaved in cycles so a 90/10 train/val split still
    contains every one of them. The first `warmup` positions of each chunk are
    unscored, because their context straddles the chunk boundary.
    """
    if not 1 <= alphabet_size <= len(LEARNABLE_POOL):
        raise ValueError(f"alphabet_size must be in 1..{len(LEARNABLE_POOL)}")

    chars, segs, masks = [], [], []

    def add(s, seg, verdict_every=None):
        for i, ch in enumerate(s):
            chars.append(ch)
            segs.append(seg)
            if i < warmup:
                masks.append(0)
            elif verdict_every is None:
                masks.append(1)
            else:
                masks.append(1 if i % verdict_every == verdict_every - 1 else 0)

    rng = random.Random(seed)

    for _ in range(n_cycles):
        if "learnable" in segments:
            # a WHOLE number of periods, so a chunk never ends mid-pattern
            # (that would make the last transition ambiguous across chunks)
            pattern = LEARNABLE_POOL[:alphabet_size]
            add(pattern * max(1, 30 // len(pattern)), "learnable")

        if "xor" in segments:
            triples = []
            for _ in range(10):
                c1, c2 = rng.choice(XOR_PAYLOAD), rng.choice(XOR_PAYLOAD)
                triples.append(c1 + c2 + ("y" if c1 == c2 else "n"))
            add("".join(triples), "xor", verdict_every=3)

    return "".join(chars), segs, masks


# --------------------------------------------------------------------------
# measurements
# --------------------------------------------------------------------------
def window_entropy_floor(ds, segs, masks, block_size):
    """Empirical conditional entropy of the next char given the last k chars.

    The ceiling on what ANY model with this window could achieve.
    """
    ids, texts = ds.ids.tolist(), ds.text
    counts = defaultdict(lambda: defaultdict(int))
    for i in range(block_size - 1, len(ids) - 1):
        counts[texts[i - block_size + 1 : i + 1]][ids[i + 1]] += 1

    per_seg = defaultdict(list)
    for i in range(block_size - 1, len(ids) - 1):
        if not masks[i + 1]:
            continue
        row = counts[texts[i - block_size + 1 : i + 1]]
        p = row[ids[i + 1]] / sum(row.values())
        per_seg[segs[i + 1]].append(-torch.log(torch.tensor(p)).item())

    return {k: sum(v) / len(v) for k, v in per_seg.items()}


@torch.no_grad()
def loss_by_segment(model, ds, cfg, segs, masks):
    """Mean loss on the val split, split by which segment each target is in."""
    model.eval()
    offset = len(ds.train)
    d = ds.val
    sums, counts = {}, {}
    for i in range(0, len(d) - cfg.block_size - 1, cfg.block_size):
        xb = d[i : i + cfg.block_size].unsqueeze(0).to(device)
        yb = d[i + 1 : i + cfg.block_size + 1].unsqueeze(0).to(device)
        logits, _ = model(xb)
        lp = F.cross_entropy(
            logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none"
        )
        for k in range(cfg.block_size):
            full = offset + i + k + 1
            if masks[full]:
                s = segs[full]
                sums[s] = sums.get(s, 0.0) + lp[k].item()
                counts[s] = counts.get(s, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}, counts


@torch.no_grad()
def xor_diagnostic(model, ds, cfg, segs, masks):
    """Mean P(y) / P(n) the model assigns at each payload pair, on real data."""
    yi, ni = ds.stoi["y"], ds.stoi["n"]
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    model.eval()
    for i in range(len(ds.train), len(ds.ids) - cfg.block_size - 1):
        if not masks[i + 1] or segs[i + 1] != "xor":
            continue
        c1, c2 = ds.itos[ds.ids[i - 1].item()], ds.itos[ds.ids[i].item()]
        if c1 not in XOR_PAYLOAD or c2 not in XOR_PAYLOAD:
            continue
        x = ds.ids[i - cfg.block_size + 1 : i + 1].unsqueeze(0).to(device)
        p = F.softmax(model(x)[0][0, -1], dim=-1)
        a = acc[c1 + c2]
        a[0] += p[yi].item()
        a[1] += p[ni].item()
        a[2] += 1

    print(f"\n{'context':<9} {'truth':<7} {'mean P(y)':>10} {'mean P(n)':>10} {'n':>5}")
    print("─" * 46)
    for ctx, (sy, sn, n) in sorted(acc.items()):
        truth = "y" if ctx[0] == ctx[1] else "n"
        print(f"{ctx:<9} {truth:<7} {sy / n:>10.3f} {sn / n:>10.3f} {n:>5}")
    print("a model that understood XOR would put ~1.0 on the truth column")


@torch.no_grad()
def transition_table(model, ds, block_size):
    """For each token, the token the model predicts next (argmax).

    Only meaningful when nothing mixes positions (block_size == 1, or a model
    with no attention), so that the prediction depends solely on the token.
    """
    model.eval()
    rows = []
    for i in range(ds.vocab_size):
        x = torch.full((1, block_size), i, dtype=torch.long, device=device)
        logits, _ = model(x)
        rows.append(logits[0, -1].argmax().item())
    return rows


@torch.no_grad()
def logit_matrix(model, ds, block_size):
    """The full (vocab x vocab) matrix of logits: input token -> output scores."""
    model.eval()
    mat = torch.empty(ds.vocab_size, ds.vocab_size)
    for i in range(ds.vocab_size):
        x = torch.full((1, block_size), i, dtype=torch.long, device=device)
        mat[i] = model(x)[0][0, -1].cpu()
    return mat


def print_transition(model, ds, block_size, target=None):
    """Print 'token -> predicted next', and flag where `target` disagrees."""
    rows = transition_table(model, ds, block_size)
    print(f"\n{'token':<7} {'predicts':<10} {'expected':<10}")
    print("─" * 30)
    for i, pred in enumerate(rows):
        ch = ds.itos[i]
        exp = target(i) if target else None
        mark = "" if exp is None else ("" if pred == exp else "   <- WRONG")
        print(f"{ch:<7} {ds.itos[pred]:<10} "
              f"{(ds.itos[exp] if exp is not None else ''):<10}{mark}")


def print_report(got, floor, counts, segments):
    print()
    print(f"{'segment':<11} {'scored':>7} {'model':>8} {'floor':>8} {'gap':>8}")
    print("─" * 46)
    for seg in segments:
        if seg not in got:
            print(f"{seg:<11} {'--':>7}  (absent from val split)")
            continue
        g, f = got[seg], floor.get(seg, float("nan"))
        print(f"{seg:<11} {counts[seg]:>7,} {g:>8.4f} {f:>8.4f} {g - f:>+8.4f}")
    print()
    print("model = what this model achieves")
    print("floor = best any model could do seeing only the last block_size tokens")
    print("gap   = shortfall not explained by missing information")
