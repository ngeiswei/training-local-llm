# micro_attention_model.py — the same architecture, shrunk until you can see
# exactly what it can and cannot learn.
#
#   n_embd   = 6        (instead of 64)
#   block_size = 3      (a 3-token window)
#   vocab    = 7 chars  (instead of 65)
#   a few hundred parameters (instead of 22,721)
#
# The corpus is synthetic and contains exactly two patterns, each with its OWN
# alphabet so their 3-grams can never collide (a collision would make the task
# ambiguous for reasons that have nothing to do with the architecture):
#
#   learnable   "abcabcabc..."         alphabet {a,b,c}
#               A deterministic trigram: after "abc" always 'a'.
#               The rule fits inside the 3-token window. A model that can
#               memorise trigrams gets this to ~0 loss.
#
#   xor         triples drawn from {p,q}, each followed by a verdict:
#                   pp -> y     pq -> n     qp -> n     qq -> y
#               i.e. y iff the two payload chars are EQUAL.
#               The information is fully inside the window (both payload chars
#               are visible), so the information-theoretic floor is ALSO ~0.
#               But XOR asks the model to COMPARE two tokens, and this
#               architecture can only form one convex combination of value
#               vectors followed by one linear readout. Measured: it plateaus
#               at ~0.49 nats and stays there out to 20,000 steps, while the
#               trigram task reaches exactly 0.0000. Whether that is a hard
#               representational limit or an optimisation failure is a fair
#               question; either way the MLP is the standard fix.
#
# Only the verdict position of each triple is scored, because the payload is
# random and therefore unpredictable by construction.
#
# The punchline is the report table: both segments have floor ~0, and only one
# of them is reachable. That gap is what the MLP fixes.
#
# Choose which segments to include:
#
#   python micro_attention_model.py                      # both (default)
#   python micro_attention_model.py --segments learnable # only the easy one
#   python micro_attention_model.py --segments xor       # only XOR
#   python micro_attention_model.py --segments learnable,xor
#   python micro_attention_model.py -v                   # also dump weights
#
# Running one segment at a time is the cleanest control: the vocabulary is then
# just that segment's alphabet, so nothing else can interfere.
import argparse
import random

import torch
import torch.nn.functional as F

import common
from attention_model import AttentionModel

SEED = 42

N_EMBD = 1
CFG = common.Config(
    block_size=1,
    batch_size=64,
    max_steps=8000,
    lr=1e-2,
    eval_interval=500,
)

EASY_ALPHABET = "abc"      # learnable segment
XOR_PAYLOAD = "pq"         # xor segment payload
XOR_VERDICT = "yn"         # xor segment answer


# --------------------------------------------------------------------------
# build the corpus
# --------------------------------------------------------------------------
ALL_SEGMENTS = ("learnable", "xor")


def build_corpus(segments=ALL_SEGMENTS, n_cycles=80, warmup=3):
    """Returns (text, segment_label_per_char, is_scored_target_per_char).

    `segments` selects which patterns to include; see ALL_SEGMENTS.

    Segments are INTERLEAVED in cycles so that a 90/10 train/val split still
    contains every one of them. The first `warmup` positions of each chunk are
    unscored, because their context straddles the chunk boundary.
    """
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

    rng = random.Random(SEED)

    for _ in range(n_cycles):
        # 1. learnable: deterministic trigram over {a,b,c}
        if "learnable" in segments:
            add("abc" * 10, "learnable")

        # 2. xor: verdict = (payload[0] == payload[1]); only verdicts scored
        if "xor" in segments:
            triples = []
            for _ in range(10):
                c1, c2 = rng.choice(XOR_PAYLOAD), rng.choice(XOR_PAYLOAD)
                triples.append(c1 + c2 + ("y" if c1 == c2 else "n"))
            add("".join(triples), "xor", verdict_every=3)

    return "".join(chars), segs, masks


# --------------------------------------------------------------------------
# reference: the best possible loss using only the last `block_size` tokens
# --------------------------------------------------------------------------
def window_entropy_floor(ds, segs, masks, block_size):
    """Empirical conditional entropy of the next char given the last k chars.

    This is the ceiling on what ANY model with this window can achieve: the
    best it could do is memorise every k-gram's successor distribution.
    """
    from collections import defaultdict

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


# --------------------------------------------------------------------------
# measure the trained model, split by segment
# --------------------------------------------------------------------------
@torch.no_grad()
def loss_by_segment(model, ds, cfg, segs, masks):
    model.eval()
    offset = len(ds.train)
    d = ds.val
    sums, counts = {}, {}
    for i in range(0, len(d) - cfg.block_size - 1, cfg.block_size):
        xb = d[i : i + cfg.block_size].unsqueeze(0).to(common.device)
        yb = d[i + 1 : i + cfg.block_size + 1].unsqueeze(0).to(common.device)
        logits, _ = model(xb)
        lp = F.cross_entropy(
            logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none"
        )
        for k in range(cfg.block_size):
            full = offset + i + k + 1          # index of the target token
            if masks[full]:
                s = segs[full]
                sums[s] = sums.get(s, 0.0) + lp[k].item()
                counts[s] = counts.get(s, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}, counts


@torch.no_grad()
def xor_diagnostic(model, ds, cfg, segs, masks):
    """Mean P(y) / P(n) the model assigns at each payload pair in real data."""
    from collections import defaultdict

    yi, ni = ds.stoi["y"], ds.stoi["n"]
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    model.eval()
    for i in range(len(ds.train), len(ds.ids) - cfg.block_size - 1):
        if not masks[i + 1] or segs[i + 1] != "xor":
            continue
        c1, c2 = ds.itos[ds.ids[i - 1].item()], ds.itos[ds.ids[i].item()]
        if c1 not in XOR_PAYLOAD or c2 not in XOR_PAYLOAD:
            continue
        x = ds.ids[i - cfg.block_size + 1 : i + 1].unsqueeze(0).to(common.device)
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


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Micro attention model: which patterns can it learn?"
    )
    parser.add_argument(
        "--segments",
        default="learnable,xor",
        help=f"comma-separated subset of {ALL_SEGMENTS} (default: all)",
    )
    parser.add_argument(
        "-v", "--values", action="store_true", help="dump the weight tensors"
    )
    args = parser.parse_args()

    segments = tuple(x.strip() for x in args.segments.split(",") if x.strip())
    unknown = set(segments) - set(ALL_SEGMENTS)
    if unknown or not segments:
        parser.error(f"unknown segment(s) {sorted(unknown)}; choose from {ALL_SEGMENTS}")

    text, segs, masks = build_corpus(segments)
    ds = common.CharDataset(text, name="micro:" + "+".join(segments))
    assert len(text) == len(segs) == len(masks)
    print("text:")
    print(text)

    common.set_seed(SEED)
    model = AttentionModel(ds.vocab_size, CFG.block_size, n_embd=N_EMBD).to(common.device)

    common.print_setup(ds, CFG, n_embd=N_EMBD)
    print(f"segments      : {', '.join(segments)}")
    print(f"corpus length : {len(text):,} chars")
    print(f"alphabet      : {''.join(ds.chars)!r}")
    print(f"parameters    : {sum(p.numel() for p in model.parameters())}")
    print()
    for seg in segments:
        n = sum(1 for s in segs if s == seg)
        scored = sum(1 for s, m in zip(segs, masks) if s == seg and m)
        print(f"  {seg:10s} {n:6,} chars, {scored:6,} scored targets")
    uniform = -torch.log(torch.tensor(1 / ds.vocab_size)).item()
    print(f"  (uniform guess over {ds.vocab_size} chars = {uniform:.4f} nats)")
    print()

    print("Model parameters before training:")
    common.print_parameters(model, show_values=args.values, rows=32, cols=32)

    common.train(model, ds, CFG)

    print("Model parameters after training:")
    common.print_parameters(model, show_values=args.values, rows=32, cols=32)

    got, counts = loss_by_segment(model, ds, CFG, segs, masks)
    floor = window_entropy_floor(ds, segs, masks, CFG.block_size)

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
    print("model = what this single-head attention model achieves")
    print("floor = best any model could do seeing only the last 3 tokens")
    print("gap   = shortfall not explained by missing information,")
    print("        i.e. what the ARCHITECTURE cannot express")

    if "xor" in segments and {"y", "n"} <= set(ds.stoi):
        xor_diagnostic(model, ds, CFG, segs, masks)

    if "learnable" in segments:
        print()
        print("--- generate 40 chars from the 'learnable' pattern ---")
        print(repr(common.generate(model, ds, CFG, "abcabc", 3, temperature=0.2)))
