# How to Run (Pendulum) — Step‑by‑Step

This guide is written for someone who has **not** used a terminal or Python
before. Follow it top to bottom. Every line in a grey box is a command: copy
it, paste it into the Terminal, and press **Return**. Each command has a
one‑line explanation above it.

It is written for **macOS**. It covers the pendulum experiments from the
paper *Learning Structure-Preserving Perturbations to Potential Energy Fields
from Images* (L4DC 2026): a pre‑trained pendulum model is adapted to a
perturbed potential with LoRA, and the perturbation is then recovered as a
formula with symbolic regression (PySR).

Do **Part 0 (one‑time setup) first**, then **Part A**. The section
**Paper results → checkpoints** below lists which provided file produced
each number in the paper.

**For scientific background** (what the perturbation experiments mean, the
exact results obtained, and why a LoRA-based approach was compared against an
earlier "frozen delta-V" approach), see `CONTEXT_HANDOFF.md` and `Summary.md`
in this folder. Note that `CONTEXT_HANDOFF.md` was written during the earlier
frozen delta‑V phase, so its result tables are from that method, not the paper. `examples/pend_delta_v_frozen_trainer.py` is the earlier
approach kept here only so the comparison in `CONTEXT_HANDOFF.md` can be
re-run; the LoRA trainer (Part A below) is the primary/final method.

---

## Part 0 — One‑time setup (do this once)

### 0.1 Open the Terminal

Press `Cmd` + `Space`, type **Terminal**, press **Return**. A window with a
text prompt opens. That is where every command below goes.

### 0.2 Go into the project folder

This moves the Terminal into the project folder you downloaded. The easiest
way: type `cd ` (with a space), then **drag the project folder from Finder onto
the Terminal window** (this pastes its path), then press **Return**. It will
look like the example below — your path may differ:

```
cd ~/Downloads/Lagrangian_caVAE-clean
```

Check you are in the right place — this should list files like `examples`,
`datasets`, `requirements.txt`:

```
ls
```

### 0.3 Install Python 3.9

This project needs **Python 3.9 specifically** (newer versions will not work
with its older libraries).

1. Open this page in a browser: <https://www.python.org/downloads/release/python-3913/>
2. Scroll to **Files**, download **“macOS 64‑bit universal2 installer”**.
3. Open the downloaded `.pkg` file and click through the installer (Continue →
   Agree → Install).

Confirm it installed (this should print `Python 3.9.x`):

```
python3.9 --version
```

### 0.4 Create a private workspace for the libraries (“virtual environment”)

This makes an isolated folder named `venv` so this project’s libraries don’t
interfere with anything else on the computer.

```
python3.9 -m venv venv
```

### 0.5 Turn the workspace on (“activate”)

**You must run this command every time you open a new Terminal window before
running anything else.** After it runs, the prompt will start with `(venv)`.

```
source venv/bin/activate
```

### 0.6 Install all required libraries

This reads `requirements.txt` and installs everything (PyTorch, Jupyter, etc.).
It downloads a lot and can take **10–30 minutes**. Wait until the prompt
returns.

```
pip install --upgrade pip
pip install -r requirements.txt
```

Setup is done. In future sessions you only repeat **0.2** (`cd ...`) and
**0.5** (`source venv/bin/activate`).

---

## Part A — Pendulum pipeline (LoRA delta‑V)

This trains a small “correction” model on top of a pre‑trained pendulum model,
then you open a notebook to look at the results.

> Make sure the prompt shows `(venv)`. If not, run `source venv/bin/activate`
> first.

### A.1 Train the pendulum LoRA model

This command does the training. It uses a provided pre‑trained base model and a
provided dataset. **Training is slow — it can run for several hours** on a
laptop. You can leave it running; it prints progress numbers. When it is done
the Terminal prompt comes back.

```
python examples/pend_delta_v_lora_r8_trainer.py \
  --pretrained_ckpt results/pend/pend-lag-cavae-T_p=4-epoch=983-step=7871.ckpt \
  --data_path datasets/pendulum-gym-image-dataset-train-reverse-angle-perturbed-10sin6_372.pkl \
  --max_epochs 1000 --T_pred 4
```

The trained model is saved automatically into the folder
`logs/pend-delta-v-lora-r8/`.

### A.2 Open the analysis notebook

This starts **Jupyter**, which opens in your web browser:

```
jupyter notebook
```

A browser tab opens showing the project files. In that tab:

1. Click the folder **`results`**, then **`pend`**.
2. Click the file **`8_deltaV_lora.ipynb`**. It opens as a notebook.
3. In the top menu choose **Run ▸ Run All Cells**.
4. Scroll down — the plots appear under the cells.

This notebook compares the LoRA‑corrected models against the true dynamics and
draws the result plots. It is already set up to read the **provided result
checkpoints** (for example `results/pend/10sin6_372_lora8.ckpt`), so it works
out of the box without you editing anything.

*(Optional — only if you want to view the model you just trained in A.1
instead of the provided one: in the notebook find the cell that sets a
checkpoint path ending in `_lora8.ckpt`, and change it to the newest `.ckpt`
file inside `logs/pend-delta-v-lora-r8/`. If unsure, skip this — the provided
checkpoint already shows the intended result.)*

When finished, go back to the Terminal and press `Ctrl` + `C` to stop Jupyter.

---

## Paper results → checkpoints

Every LoRA result in the paper comes from one of these provided files. All of
them are fine‑tuned (rank‑8 LoRA, `examples/pend_delta_v_lora_r8_trainer.py`)
from the same base model,
`results/pend/pend-lag-cavae-T_p=4-epoch=983-step=7871.ckpt`, which was trained
by `examples/pend_lag_cavae_trainer.py` on
`datasets/pendulum-gym-image-dataset-train-reverse-angle-stable-down-2.pkl`.

| Paper row | True ΔV | Checkpoint (`results/pend/`) | Trained on (`datasets/pendulum-gym-image-dataset-train-reverse-angle-perturbed-…`) |
|---|---|---|---|
| Polynomial 1 | 0.0583 θ⁴ | `poly_cubic_0_1125_lora8.ckpt` | `…-poly-cubic.pkl` |
| Polynomial 2 | 0.1167 θ⁴ | `poly_cubic_0_2250_lora8.ckpt` | `…-poly-cubic-med-2250.pkl` |
| Polynomial 3 | 0.5770 θ⁴ | `poly_cubic_1_1125_lora8.ckpt` | `…-poly-cubic-large.pkl` |
| Trigonometric 1 | 2.92 cos(2.372 θ) | `10sin2_372_lora8.ckpt` | `…-10sin2_372.pkl` |
| Trigonometric 2 | 1.58 cos(4.372 θ) | `10sin4_372_lora8.ckpt` | `…-10sin4_372.pkl` |
| Trigonometric 3 | 1.08 cos(6.372 θ) | `10sin6_372_lora8.ckpt` | `…-10sin6_372.pkl` |

The notebook in A.2 is set to **Trigonometric 3**. To see another row, change
`CKPT_DELTA_V` and `perturbation_config` in its Configuration cell. For the
polynomial rows, PySR uses only `+ − ×` (no `sin`/`cos`), as described in the
paper.

`results/pend/archive/` holds older checkpoints that are **not** used in the
paper: the earlier frozen delta‑V runs (kept for comparison), early LoRA runs,
and a LoRA + latent‑loss variant.

**Frozen delta‑V comparison.** `results/pend/8_deltaV_retrain.ipynb` is the
analysis notebook for the earlier frozen delta‑V method. It is set to
`archive/10sin6_372.ckpt`, the frozen model trained on the same
`10sin6_372` data as the paper's `10sin6_372_lora8.ckpt`, so the two notebooks
can be compared side by side. Open it the same way as in A.2.

If PySR fails to start inside Jupyter, make sure the notebook's kernel is the
project's Python environment (the one from step 0.4), not another Python on
the computer: PySR sets up its Julia packages for whichever Python runs it.

---

## Quick reference

| Task | Command / file |
|---|---|
| Activate the workspace (every new Terminal) | `source venv/bin/activate` |
| Pendulum analysis notebook | `results/pend/8_deltaV_lora.ipynb` |
| Start Jupyter | `jupyter notebook` |
| Stop Jupyter | `Ctrl` + `C` in the Terminal |

## Common problems

- **`command not found: python3.9`** — Python 3.9 isn’t installed; redo step 0.3.
- **Commands fail and the prompt has no `(venv)`** — run `source venv/bin/activate`.
- **`pip install` is slow / seems stuck** — it is downloading large files; give
  it up to 30 minutes before worrying.
- **Jupyter didn’t open a browser** — copy the `http://localhost:8888/...` link
  the Terminal printed and paste it into a browser.
- **A notebook cell shows a red error** — use **Kernel ▸ Restart Kernel**, then
  **Run ▸ Run All Cells** again from the top.
- **Training seems to never finish** — these models train for many hours on a
  laptop; this is expected. You can stop early with `Ctrl` + `C`; partial
  checkpoints are still saved in the `logs/` folder.
