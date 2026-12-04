# frozen-dit-tracks

CPU check of the point-track readout from **Reading Point Tracks from Frozen Video Diffusion Transformers** (Scharr and Favaro, University of Bern, [arXiv:2612.05472](https://arxiv.org/abs/2612.05472)). The official code is MIT: [luca-scharr/frozen-dit-tracks](https://github.com/luca-scharr/frozen-dit-tracks). `tracker.py` and `visibility.py` are vendored unmodified. The DiT weight loader is not. See `NOTICE` and `vendor/frozen_dit_tracks/VENDORED.md`.

The readout builds a bidirectional softmax of queries and keys (Equation 1), weights heads by peak score (Equation 2), samples the source row bilinearly, and takes a 5×5 score-weighted mean (Equation 3). Visibility uses the peak and the cycle error. All of the paper's settings were chosen on 20 labelled Kubric clips and transferred unchanged. This demo does the same kind of selection, on 20 labelled synthetic clips, and then freezes it.

No CogVideoX, Wan2.1 or Cosmos checkpoint is downloaded. The features are a Gaussian pool of the clip's RGB, embedded as queries and keys. That is a stand-in, not a video diffusion transformer. The numbers below from the paper were not re-run.

## What the paper reports (quoted, not re-run)

TAP-Vid first mode, 0–100. Table 1, CogVideoX-2B at 480×720: DAVIS **45.21 AJ / 61.27 δ / 76.14 OA**, Kinetics **44.00 / 59.53 / 79.08**. Wan2.1-1.3B at 480×832: DAVIS **43.64 / 57.42 / 79.22**, Kinetics **38.98 / 53.10 / 79.55**. Cosmos-Predict2-2B at 480×720: DAVIS **39.73 / 54.83 / 74.64**, Kinetics **39.63 / 54.70 / 77.58**. Cosmos-Predict2-2B at 704×1280, DAVIS: **39.93 / 56.37 / 70.52**. RGB-Stacking, CogVideoX-2B: **54.21 AJ** (CoTracker3 on the same queries is 74.49). The repository's `PAPER_RESULTS` also lists RGB-Stacking δ 73.49 and OA 77.70.

Table 1 trained references, not re-run: CoTracker3 DAVIS 64.45 / 77.13 / 90.90 and Kinetics 54.35 / 65.99 / 89.43. TAPNext DAVIS 64.48 / 77.29 / 91.71 and Kinetics 54.94 / 65.23 / 90.06.

Table 2, same videos and the official first-query metric. CogVideoX DAVIS, HeFT 32.11 / 47.44 / 77.99, ours − HeFT **+13.10 AJ [+9.28, +17.29]**. Wan, HeFT 34.33 / 48.94 / 79.04, **+9.31 [+6.91, +11.70]**. Cosmos at 704×1280, HeFT 41.47 / 58.07 / 79.19, **−1.54 [−4.81, +1.82]** (the interval includes zero). On 1,144 Kinetics clips the AJ gains are **+18.62 [+18.06, +19.20]** for CogVideoX and **+12.77 [+12.29, +13.23]** for Wan. Adapted DiffTrack plus visibility on CogVideoX DAVIS is 33.46 / 45.04 / 74.14.

Table 3, fixed CogVideoX features. Replacing argmax with the 5×5 mean, bilinear sampling and token-centre coordinates, raises DAVIS δ by **+13.56 [+11.31, +15.95]**. Rounding those predictions to token centres removes **12.42 [10.20, 14.78]**, leaving **+1.15 [+0.71, +1.62]**. Bilinear sampling and the local mean interact by **+9.82 [+7.84, +12.06]**. On Wan the local-decoding gain is **+11.18 [+9.40, +13.00]**.

Table 4: uniform head averaging is DAVIS AJ 42.96 and δ 58.37. Peak weighting is 45.21 and 61.27, a δ gain of **+2.90 [+2.24, +3.59]**. Kubric δ for that row is 69.74.

Table 5, larger checkpoints after the same synthetic selection: CogVideoX-5B DAVIS AJ **39.06** (ΔAJ **−6.15 [−8.17, −4.40]** against 2B), Wan2.1-14B **42.33** (ΔAJ **−1.31 [−3.33, +0.61]**), Cosmos-Predict2-14B **41.67** (ΔAJ **+1.94 [+0.08, +3.74]**).

Section 4.5: CogVideoX-2B tracking averages **18.77 s per DAVIS video on one H100 NVL**. The repository README rounds this to 19 s and a 7 GB peak. Selected settings, from the paper and `configs.py`: CogVideoX-2B block 17, t = 19, β = 2, visibility combo (0.16, 1.0); Wan2.1-1.3B block 18, t = 129, β = 2, cycle threshold 1.5; Cosmos-Predict2-2B block 26, t = 308, β = 1, combo (0.08, 1.75). The 20 Kubric clips are `movi_e_val_00000` through `movi_e_val_00019` (5,120 queries).

None of those runs are repeated here.

## Hypothesis (pre-registered)

On 256×256 clips, 16 frames, six coloured disks, seeds 0/1/2, three motions (translate, bounce, occlude). Queries are the first visible frame. The metric is TAP-Vid first-mode δ^x_avg (mean of the fractions inside 1, 2, 4, 8 and 16 pixels) and average Jaccard, on a 0–100 scale, averaged over the nine clips with equal weight:

1. Readout δ^x_avg is at least **60**.
2. The same features with a 1×1 window (argmax) trail by at least **12**.
3. Rounding the 5×5 predictions to token centres drops δ by at least **8**.
4. Average Jaccard is at least **40**.
5. A static copy of the query trails by at least **25** on δ.

PASS is all five. PARTIAL is δ at least 45, an argmax gap of at least 5, a rounding drop of at least 4, AJ at least 25, and a static gap of at least 10. FAIL is anything else. Breakpoints are not in the status. Argmax and the rounded row use the readout's visibility mask, so they differ in position only.

Beta is chosen by δ on 20 other clips (seeds 100–119, kinds cycling translate / bounce / occlude), with every point marked visible. The visibility rule is then chosen by AJ on those same clips, on the paper's grids. Ties: smaller beta; then combo, then always, then the rule name, then the smaller threshold sum. Seeds 0/1/2 are not in that choice. The stand-in width and the colour scale (800) are fixed in `config.yaml` and are not part of the search. A unit test on an off-centre point, and seed 99, checks the decoder. It does not set a bar.

The 20 clips and the nine eval clips are the same generator. This is not a transfer test onto DAVIS or Kinetics.

## Run (CPU)

```bash
cd apps/frozen-dit-tracks
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

Install PyTorch from the CPU index if a CUDA wheel would be fetched: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. `ffmpeg` is required for the MP4 and the GIF. Without it the script still writes the PNG and does not abort. No GPU.

`notebooks/frozen_dit_colab.ipynb` refuses to download weights and refuses to start. A GPU run of CogVideoX, Wan or Cosmos needs Gyanateet's yes.

After the run, from this directory:

```bash
python3 -m http.server --bind 127.0.0.1 43135
```

Then open `http://127.0.0.1:43135/viewer/`.

## Status

The bars in `experiments/exp1_cpu_readout/config.yaml` are the pre-registered bar. `./run_all.sh` writes `status.json`, `results.md`, the figure, and the clip. The scored seeds are not part of this text until that run is recorded.

## What this does not claim

The DAVIS and Kinetics tables, the HeFT gaps, the Table 3 interaction, the Table 5 scaling comparison, and the 18.77 s H100 timing are quoted above and were not re-run. A δ on synthetic disks is not 61.27. The stand-in has no VAE, no DiT block, and no learned head.

## Licences

App harness: **MIT** (`LICENSE`). Vendored readout: **MIT**, Luca Scharr and Paolo Favaro (`vendor/frozen_dit_tracks/LICENSE`). The Apache-2.0 TAP-Vid file in the upstream repository is not included. No paper figures are copied.
