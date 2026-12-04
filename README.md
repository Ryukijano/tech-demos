# Sticky tech-demos

**[View on GitHub Pages →](https://ryukijano.github.io/tech-demos/)**

One monorepo for sticky / bookmark-worthy tech demos. Prefer adding a new `apps/<slug>/` forever — do **not** create one repo per demo.

## Layout

| Path | What |
| --- | --- |
| `apps/llamacpp-decision-models/` | Decision Models UI against llama.cpp `POST /v1/systemone` (mock offline) |
| `apps/jepa-anything/` | JEPA-Anything Colab notebook + dry-run / light-checkpoint scripts |
| `apps/pixelumm/` | PixelUMM image-understanding kit (GPU + noncommercial weights) |
| `apps/embeddinggemma-2/` | EmbeddingGemma 2 text similarity search (Python API + Vite UI) |
| `apps/active-borylation/` | Active learning + EquiformerV2 regioselectivity for C–H borylation (CPU, GPL-3.0 app) |
| `apps/bone-suppression-cxr/` | Qure.ai chest X-ray bone / lung-component suppression on CPU, pre-registered stability test (CC BY-NC-SA 4.0 app, research only) |
| `apps/binary-discrete-diffusion-sudoku/` | Binary Discrete Diffusion Sudoku CPU toy vs masked baseline (arXiv:2610.28543; independent re-implementation, no official code) |
| `apps/sae-text-detector/` | Auditable SAE AI-text detector via official DetectorScope on CPU (arXiv:2610.30006; Apache-2.0) |
| `apps/nanodreamer-minatar/` | Clean-room NanoDreamer-style world model on MinAtar (Breakout + Space Invaders); upstream unlicensed — no source vendored |
| `apps/looped-transformer-toy/` | Clean-room full-stack looped transformer on multi-digit addition (arXiv:2610.40325; no official code) |
| `apps/more-experts-toy/` | Clean-room MoRE (Mixture of Reused Experts) char-LM toy vs matched MoE (arXiv:2609.18176; official code not vendored) |
| `apps/jepa-platonic-toy/` | Clean-room Platonic JEPA cross-modal alignment toy (arXiv:2610.39302; official prh-proof not vendored) |
| `apps/world2vec-toy/` | Clean-room world2vec continuous-time latent dynamics on a rendered pendulum (arXiv:2610.40637; official code not released) |
| `apps/flexglue-doppelganger/` | FlexGlue covisibility head vs doppelganger pairs on CPU ONNX (arXiv:2610.32976; DINOv3 HF weights not used) |
| `apps/value-forcing-toy/` | Clean-room Value Forcing flow-Bellman return distributions on a tiny MRP (arXiv:2611.02160; official MIT code not vendored) |
| `apps/mujoco4-speculative-contacts/` | MuJoCo 4.0.0 speculative contacts vs a thin wall (CPU, Apache-2.0; flag on/off tunneling sweep) |
| `apps/qmapanything-token-quant/` | Clean-room QMapAnything token-quant toy: Hadamard vs row-selective W4A4/W8A8 (arXiv:2611.07955; code not released; CPU, FAIL) |
| `apps/emeans-vs-kmeans/` | FAISS 1.16.0 e-means vs Lloyd k-means on CPU (arXiv:2611.09501; FAISS not vendored; PARTIAL) |
| `apps/raco-rotation-keypoints/` | VisMatch 1.4.0 RaCo vs ALIKED-N16 repeatability under in-plane rotation (arXiv:2602.15755; CPU, PASS) |
| `apps/dejaview-loop-knob/` | Déjà View (DVLT) loop-count K as a CPU compute/quality dial (arXiv:2605.30215; official code not vendored; NVIDIA weights non-commercial; PARTIAL) |
| `apps/stable-envs-state-replay/` | stable-envs 0.1.0 state storage vs PNG/npz frames on CPU (arXiv:2611.23151; library not vendored; PASS) |
| `apps/willow-stability-timelike/` | Surface-code stability toy on CPU: timelike Λ_T, leakage knee, walking analogue (arXiv:2611.21578; stim/PyMatching not vendored; PASS) |
| `apps/lattice-surgery-teleport/` | Logical teleportation by lattice surgery on CPU: failure vs distance under uniform circuit noise (arXiv:2611.23165; stim/PyMatching not vendored; PASS) |
| `apps/ebr-test-time-descent/` | Official EBR Sudoku-Extreme checkpoint on CPU: accuracy past the 4-segment halt, energy AUROC (arXiv:2611.08977; upstream MIT cloned at run time; PASS) |
| `apps/jepa-latent-maps/` | Clean-room JEPA content–geometry toy on a 7×7 grid: VICReg vs SVReg vs Slow SVReg (AGL-TR-2026-04, doi:10.5281/zenodo.24356797; no official code; CPU, FAIL) |
| `apps/rl-rollout-replay/` | Clean-room GRU addition toy: ML replay vs naive REINFORCE replay of archived rollouts (arXiv:2611.33102; no official code; CPU, FAIL) |
| `apps/alf-feedback-transformer/` | Attention Latent Feedback vs last-state FBT vs a vanilla transformer on a register-checksum trace (arXiv:2611.31154; official MIT code not vendored; CPU, PARTIAL) |
| `apps/physcap-mass-stiffness/` | Clean-room PhysCaP lift-torque mass and squeeze-fit stiffness on a MuJoCo arm (arXiv:2608.21031; real-robot PhysX code not released; CPU, PASS) |
| `apps/worldreforge-failure-physics/` | Clean-room WorldReforge analogue: success-only vs failure-augmented grasp dynamics on a planar gripper (arXiv:2611.33925; official Apache-2.0 code not vendored; CPU, FAIL) |
| `apps/codecmem-warp-tubelets/` | Clean-room CodecMem warp-then-tubelet memory on scrolling noise (arXiv:2612.04174; no code released; CPU, PASS) |
| `apps/frozen-dit-tracks/` | Frozen DiT point-track readout on a CPU colour stand-in (arXiv:2612.05472; MIT tracker vendored; no DiT weights; PASS) |
| `tracking/seen-bookmarks.json` | X bookmarks already turned into demos (`url`, `slug`, `date`) |
| `docs/` | GitHub Pages showcase site (static HTML/CSS) |
| `AGENTS.md` | Rules for future cloud agents |
| `bunfig.toml` | Bun install policy (`minimumReleaseAge = 259200`) |

## Prerequisites

- [Bun](https://bun.sh) for the JS/TS UIs
- Python 3.10+ for EmbeddingGemma, JEPA, and PixelUMM scripts
- Optional: recent [llama.cpp](https://github.com/ggml-org/llama.cpp) / `llama` CLI for a real Decision Model backend
- Optional: NVIDIA GPU + large disk for JEPA domain checkpoints and PixelUMM (~15B params)

## Run each app

### 1. Decision Models UI

```bash
cd apps/llamacpp-decision-models
bun install
bun run dev -- --host 127.0.0.1 --port 43121
```

Open http://127.0.0.1:43121 — mock mode works with no GPU. For a real backend see `apps/llamacpp-decision-models/scripts/serve-example.sh`.

### 2. JEPA-Anything

```bash
cd apps/jepa-anything
python3 scripts/dry_run.py          # no weights required
# With GPU / HF download:
python3 scripts/run_light_inference.py --download
```

Colab: open `apps/jepa-anything/notebooks/jepa_anything_demo.ipynb`.

### 3. PixelUMM

```bash
cd apps/pixelumm
python3 scripts/smoke_test.py       # fails gracefully without GPU/weights
# Full image understanding (GPU + checkpoint):
bash scripts/run_image_vlm.sh
```

### 4. EmbeddingGemma 2

```bash
cd apps/embeddinggemma-2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python server/app.py                # API on :43122
# In another shell:
cd web && bun install && bun run dev -- --host 127.0.0.1 --port 43123
```

Open http://127.0.0.1:43123 — paste a query and rank a tiny local corpus.

## Agent notes

See [AGENTS.md](./AGENTS.md). Screenshot + video artifacts belong with each runnable UI under `apps/<slug>/artifacts/`.
