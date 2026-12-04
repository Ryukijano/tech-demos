# frozen-dit-tracks

CPU check of the point-track readout from **Reading Point Tracks from Frozen Video Diffusion Transformers** (Scharr and Favaro, University of Bern, [arXiv:2612.05472](https://arxiv.org/abs/2612.05472)). The official code is MIT: [luca-scharr/frozen-dit-tracks](https://github.com/luca-scharr/frozen-dit-tracks). `tracker.py` and `visibility.py` are vendored unmodified. The DiT weight loader is not. See `NOTICE` and `vendor/frozen_dit_tracks/VENDORED.md`.

The readout settings in this demo, β and the visibility rule, were chosen on 20 labelled synthetic clips and then frozen. Seeds 0, 1 and 2 were not used for that choice.

![panel](artifacts/frozen-dit-tracks.png)

*Seed 0, translate. Ground truth, the 5×5 readout, and argmax. Argmax walks on token centres. Video: [`artifacts/frozen-dit-tracks.mp4`](artifacts/frozen-dit-tracks.mp4).*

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

The 20 clips and the nine eval clips are the same generator, with different seeds and kinds. The run refuses to score if a labelled clip is in both sets. This is not a transfer test onto DAVIS or Kinetics.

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

## Status (honest): **PASS**

The bars were committed in `60b6723845a1cdcf6bf872f7fd8a122184796ab1`, before seeds 0/1/2, and were not edited. The first scored table repeated six of the nine eval clips inside the selection set: the path depended on `seed % 5` and on parity, and `(seed * 5) % 5` is always 0. That table is withdrawn. Paths now use the full seed and the motion kind. The geometry fix is `2e0711f318b8e807cd6c711715f27acf8b3c785a`, committed before this rescore. Selection, the nine clips, and the breakpoints took 7.8 s.

The 20 clips chose **β = 4** and **raw score > 0.19**. On that set, δ was 65.58, 69.80, 70.93 and 71.26 for β = 0, 1, 2 and 4. β = 4 is the top of the pre-registered grid, and the step from 2 to 4 is 0.33. The grid was not extended. Visibility AJ on the same 20 clips: raw 63.45, combo 63.35, median3 63.32, cycle-median3 61.25, cycle 61.00, always 57.86. The paper's CogVideoX rule is combo (0.16, 1.0) and its β is 2. Those were not re-selected here.

| Check | Bar | Result |
| --- | --- | --- |
| δ^x_avg | ≥ 60 | **met** (72.26 ± 4.62) |
| δ − argmax | ≥ 12 | **met** (36.31) |
| δ − rounded | ≥ 8 | **met** (35.68) |
| Average Jaccard | ≥ 40 | **met** (63.52 ± 6.71) |
| δ − static copy | ≥ 25 | **met** (64.80) |

Argmax is 35.95 ± 3.12. Rounding the 5×5 mean to token centres leaves 36.58 ± 3.09, which is 0.63 above argmax. Occlusion accuracy is 96.79 ± 4.28. The ± values are the sample standard deviation across the nine clips. A clip takes about 0.09 s on this CPU. That is not the paper's 18.77 s on an H100.

### Per seed (mean of the three motions)

| Seed | δ readout | δ argmax | δ rounded | AJ | OA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 68.93 | 32.85 | 34.11 | 60.75 | 97.41 |
| 1 | 76.41 | 38.48 | 38.85 | 66.72 | 95.93 |
| 2 | 71.44 | 36.52 | 36.78 | 63.08 | 97.04 |

![plot](experiments/exp1_cpu_readout/plot.png)

*Left: δ^x_avg. The dashed line is the pre-registered bar at 60. Right: average Jaccard, bar at 40. Error bars are the standard deviation across seeds 0, 1 and 2.*

Tables: `experiments/exp1_cpu_readout/results.md` and `results.csv`. Verdict: `status.json`.

## Breakpoints

Seed 0, same frozen β and visibility, not in the status.

| Case | δ readout | δ argmax | AJ | OA |
| --- | ---: | ---: | ---: | ---: |
| Pool σ = 0, radius 1.5 | 0.67 | 0.67 | 0.00 | 0.00 |
| Duplicate colour | 12.22 | 7.11 | 0.00 | 5.56 |
| Pixel noise σ = 40 | 72.22 | 33.78 | 67.39 | 100.00 |
| Occluded on frames 2–13 | 63.33 | 30.00 | 36.79 | 86.67 |
| Static disks | 76.67 | 33.33 | 71.82 | 100.00 |
| Speed ×4 | 77.56 | 33.33 | 71.23 | 100.00 |
| Corner start | 88.00 | 30.67 | 85.00 | 100.00 |
| 49 frames | 75.97 | 33.96 | 69.67 | 100.00 |
| 0.5 px/frame | 75.78 | 33.56 | 69.98 | 100.00 |
| First visible frame is 8 | 65.71 | 30.00 | 57.48 | 100.00 |

The collapsed pool removes the mass that sits between token centres: δ falls to 0.67 and matches argmax, and the visibility rule marks the tracks occluded. Duplicate colours make the match ambiguous and δ falls to 12.2. Noise of σ = 40 on the 0–255 image does not remove the colour, and δ stays at 72.2. Speed ×4 still tracks, because a unique colour is a global match, not a local search. A static off-centre disk is where the static copy scores 100 and the readout scores 76.7; argmax is still at 33.3, so the between-centre gap does not require motion. Half a pixel per frame leaves the static copy at δ 54.7. A long occlusion drops AJ to 36.8: the point is found again when it reappears, and the visibility calls on the hidden frames are the miss. The 49-frame clip stays at 76.0 and uses 4 anchor passes. The unit test, not this table, checks the paper's statement that 50 frames take five passes.

## What this does not claim

What ran was the vendored readout on a colour stand-in. The unit test checks two code facts from the paper and the repository: 50 frames with the anchor at frame 0 produce five passes, and the 5×5 mean recovers a Gaussian peak that sits off a token centre. The scored gap, +36.31 δ against argmax on these disks, is not Table 3's **+13.56**. The 0.63 that remains after rounding is not the paper's **+1.15**. The withdrawn overlapping-clip table is not a result.

The DAVIS and Kinetics tables, the HeFT gaps, the Table 3 interaction, the Table 5 scaling comparison, and the 18.77 s H100 timing are quoted above and were not re-run. A δ on synthetic disks is not 61.27. The stand-in has no VAE, no DiT block, and no learned head. The 20 clips and the nine eval clips are drawn from the same generator, so this is not the paper's transfer onto real video.

## Licences

App harness: **MIT** (`LICENSE`). Vendored readout: **MIT**, Luca Scharr and Paolo Favaro (`vendor/frozen_dit_tracks/LICENSE`). The Apache-2.0 TAP-Vid file in the upstream repository is not included. No paper figures are copied.
