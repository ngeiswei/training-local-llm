# How to train your own LLM

## Setting up the environment

### PyTorch Prerequisites

1. Make sure you are under the `render` group, if not type and reboot:

```bash
sudo usermod -aG render "$USER"
```

2. Test that you can open your HIP compute interface

```bash
test -r /dev/kfd && test -w /dev/kfd && echo "kfd: rw OK" || echo "kfd: still no access"
```

which should output

```
kfd: rw OK
```

3. Setup Python environment


```bash
python3 -m venv .venv
source .venv/bin/activate
```

4. Update setuptools

```bash
pip install --upgrade pip wheel setuptools
```

5. Install PyTorch

```bash
pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/rocm7.2
```

6. Install NumPy

```bash
pip install numpy
```

7. Install Matplotlib (only needed for the visualizer)

```bash
pip install matplotlib
```

## Training the bigram model

`bigram.py` trains the smallest possible language model: a single 65×65 table that maps each character to a score for every possible next character. It is called a *bigram* model because it only ever looks at one character of context.

### Run it

```bash
source .venv/bin/activate
python bigram.py
```

The loss should fall from about `4.17` — the "no idea" baseline, `ln(65)` — toward `2.5`, followed by a sample of text that looks vaguely Shakespearean but is nonsense. That is expected: the model has no memory beyond one character.

### What the table means

The table is a first-order Markov chain. Row `i` holds the scores for whatever follows character `i`; after a softmax, that row *is* the probability distribution `P(next | previous)`. The model is therefore a 65-state transition matrix, learned by gradient descent.

The clearest signal is the cell at row `q`, column `u`: after training it lights up, because the model discovered that `u` almost always follows `q` in English. Nothing about that was programmed — it falls out of the loss.

### Watch it learn

```bash
python viz_table.py all
```

This trains the model while snapshotting the table every 20 steps, renders each snapshot as a heatmap, and stitches the frames into a video. Outputs land in `viz/`:

| file | what it is |
|---|---|
| `table.mp4` | the animation, 150 frames |
| `table.gif` | the same, as a looping GIF |
| `contact_sheet.png` | twelve moments in one image |
| `table_history.npz` | the raw snapshots |

Each frame shows two views of the same table: the raw logits (red = favoured, blue = disfavoured) and the row-wise softmax (yellow = high probability). The title tracks the step, the loss, and what the model currently thinks follows `q`.

![bigram table over training](viz/contact_sheet.png)

The colour scale is fixed across all frames, so early frames look washed out and later ones fill in — that is the table genuinely gaining structure, not a rescaling artefact. Zoom in on the PNG to read the axis labels; the rows for `q` and for space are the most informative.

To re-render after changing colours or layout, without retraining:

```bash
python viz_table.py render
python viz_table.py encode
```

### Why this matters

The bigram cannot use context: its output depends only on the current character. That is precisely the limitation that attention removes, so this table is the baseline against which every later model is measured.

## License

Dual licensed, at your option, under either of:

- [GPL-3.0](LICENSE) — see `LICENSE`
- [MIT](LICENSE-MIT) — see `LICENSE-MIT`

In other words: you may use this code under the terms of the GPL-3.0, or under the much more permissive terms of the MIT license. Pick whichever suits you.
