# codecmem-warp-tubelets

CPU toy of the **CodecMem** tubelet codec (Zhu, Liu, Berner, Sun, Shen, Huang, Li, Mazumdar, Karp, Liu, Turki, Wetzstein, Armeni, De Mello, and Trevithick, [arXiv:2612.04174](https://arxiv.org/abs/2612.04174)). To encode a window, the codec warps its own reconstruction of the previous frame with estimated flow and stores extra multi-scale tubelets only where that warp is still wrong.

Found via two bookmarked X posts, by [@liyuan_zz](https://x.com/liyuan_zz/status/2128526423971233955) and [@_akhaliq](https://x.com/_akhaliq/status/2128584209233228259). Neither post was fetched. The abstract, Table 1, Table 4, and the 28 dB quality gate were checked on the [paper HTML](https://arxiv.org/html/2612.04174) and the [project page](https://research.nvidia.com/labs/amri/projects/codecmem). No CodecMem code release is linked from either. FastGen is Apache-2.0 and is not vendored. This directory is a clean-room reading of Section 4.1 and Supplement A. See `NOTICE`.

![panel](artifacts/codecmem-warp-tubelets.png)

*Seed 0, horizontal scroll. The error image is black because the residual is far below an 8× gain. Video: [`artifacts/codecmem-warp-tubelets.mp4`](artifacts/codecmem-warp-tubelets.mp4).*

## What the paper reports (quoted, not re-run)

On the long-context benchmark, CodecMem's inference cost is **0.32 PFLOPs** per chunk and dense attention's is **5.73 PFLOPs** (Table 1), which is the abstract's **18×**. CodecMem retrieval fg-PSNR is 21.15, tracking is 99.5% in distribution and **90.8%** past the training length (dense attention 85.2%), spatial PSNR is 19.97, average rank 1.5, KV cache 5.2 GB. Table 4, selection on one H100: the full codec is 25.45 dB at **126 fps**; storing motion and residuals instead drops to 22.53 dB. The project page also quotes 118 fps at 1024×576 and 126 fps at 640×544. The in-context pushing policy uses a quality gate of **28 dB**. RoboMME success is 71.3%. VBench total for the distilled model is 84.43. None of those runs are repeated here.

## Hypothesis (pre-registered)

On 64×64 scrolling grayscale-noise clips with a bouncing 5×5 red sprite (49 frames, window of 4), seeds 0/1/2, three motions (horizontal, vertical, diagonal). The diagonal clip also carries a blue sprite. The probe reads only the red one:

1. Codec reconstruction PSNR, capped at 99 dB, is at least **28 dB**.
2. Tokens (the sink frame as 8×8 patches, plus one token per tubelet) are at most **0.20** of dense patches.
3. Codec PSNR beats equal-budget uniform space-time subsampling by at least **2 dB**.
4. Codec PSNR beats an equal-budget no-warp residual codec by at least **1 dB**.
5. Sprite RMSE read from stored thumbnails only is at most **4 px**, and is not higher than the uniform readout.
6. The same readout on dense patches is at most **1.5 px** (the probe is not broken).

PASS is all six. PARTIAL is codec PSNR at least 24 dB, token ratio at most 0.35, probe RMSE at most the uniform RMSE plus 1 px, and codec PSNR at least the no-warp PSNR. FAIL is anything else. Breakpoints are not in the status.

Thresholds live in `experiments/exp1_cpu_tubelets/config.yaml` and in the list above. They were committed before seeds 0/1/2. A unit test on seed 99 checks flow sign, a static clip, and that an empty token list cannot see the sprite. It did not set a bar.

## Codec

Each window is predicted by one integer flow, one vector per 8×8 tile, searched at full resolution over ±8 px and reused for every frame in the window (`P_k = W(P_{k-1}, m_1)`). A tile whose warp does not beat a copy by 0.1/255 in mean absolute error is set to zero. Candidates are 8, 16, and 32 px on a stride-s grid. Each is stored as an 8×8 thumbnail (exact at scale 8, area-pooled and bilinearly upsampled otherwise) and counts as **one** token. Greedy selection adds the candidate that removes the most squared error, skips a box already at 28 dB, and stops at 32 tubelets or at a non-positive score. 32 is 12.5% of the 256 dense patch-tokens in a 4-frame window, the fraction the paper evaluates. After selection the window is rebuilt frame by frame with a fresh flow, and each thumbnail block keeps whichever of the warp and the thumbnail is closer to the original. The flow is an encode-time side computation. It is not a stored token. The position probe reads only the thumbnails.

The flow is **not** DIS. DIS runs at half resolution with a coarse-to-fine pyramid. This search is exhaustive integer SSD. That is the main fidelity gap, together with the missing VAE and DiT.

## Run (CPU)

```bash
cd apps/codecmem-warp-tubelets
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

`ffmpeg` is required for the MP4 and the GIF. Without it the script still writes the PNG and does not abort. `./run_all.sh` runs the unit checks, seeds 0/1/2, the breakpoints, the figure, and the video. No GPU.

The Wan2.1 ladder is not run. `notebooks/codecmem_wan_colab.ipynb` refuses to download weights. That job needs NVIDIA GPUs of the class in Section 5.1 (16 GB300s for the 1.3B causal fine-tune; Table 4's 126 fps is one H100). A budget for it needs Gyanateet's approval.

After the run, from this directory:

```bash
python3 -m http.server --bind 127.0.0.1 43134
```

Then open `http://127.0.0.1:43134/viewer/`.

## Status (honest): **PASS**

Threshold commit, before seeds 0/1/2: `32e577167290675213586fd31700ae57100cdc4c`. The bars were not edited after that commit. The seeds, the sweep, and the breakpoints took 16.0 s. `./run_all.sh` including the unit checks, the figure, and the video was about 19 s.

| Check | Bar | Result |
|---|---|---|
| Codec PSNR | ≥ 28 dB | **met** (67.68 ± 15.84) |
| Token ratio | ≤ 0.20 | **met** (0.077 ± 0.001) |
| Codec − uniform | ≥ 2 dB | **met** (58.81) |
| Codec − no warp | ≥ 1 dB | **met** (55.74) |
| Sprite RMSE from thumbnails | ≤ 4 px | **met** (0.02 ± 0.02) |
| Codec RMSE ≤ uniform RMSE | strict | **met** (0.02 vs 21.14 ± 3.31) |
| Dense readout RMSE | ≤ 1.5 px | **met** (0.02 ± 0.03) |

Every one of the nine clips is between 44.99 dB and the 99 dB cap. The ±15.84 dB is that mix: four clips sit on the cap and five sit between 45 and 56 dB. 50 dB is a mean squared error of 10⁻⁵, which is why the ×8 error image is black. Uniform subsampling at the same token count is 8.87 ± 0.05 dB. The no-warp residual codec is 11.94 ± 0.02 dB. Encode rate on this CPU, 64×64, is **118.9 ± 2.7 frames/s**. That is a measured number for this toy. It is not the paper's 126 fps on an H100. A border clamp in the coarse-thumbnail resize was corrected after the first official run. Codec PSNR, the token ratio, and the sprite readout did not move. The no-warp PSNR moved by 0.02 dB.

### Per seed (mean of the three motions)

| Seed | Codec PSNR | Uniform | No warp | Ratio | Codec RMSE | Uniform RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.91 | 8.87 | 11.91 | 0.078 | 0.01 | 20.44 |
| 1 | 69.76 | 8.92 | 11.97 | 0.079 | 0.01 | 18.23 |
| 2 | 82.38 | 8.83 | 11.94 | 0.076 | 0.05 | 24.75 |

No-warp still finds the sprite. Its probe RMSE is 0.55 ± 0.17 px, because a red square is a large residual and the greedy picker takes it. The reconstruction stays near 12 dB because the scroll is not stored. The position read does not use the flow.

![plot](experiments/exp1_cpu_tubelets/plot.png)

*Left: PSNR against tokens stored. The star is the pre-registered 28 dB gate. Right: sprite RMSE from stored thumbnails. The dashed line is the 4 px bar.*

Tables: `experiments/exp1_cpu_tubelets/results.md` and `results.csv`. Verdict: `status.json`.

## Breakpoints

Seed 0, not in the status. Same 28 dB gate and 12.5% window cap.

| Case | Codec PSNR | Ratio | Codec RMSE | Uniform RMSE | No-warp PSNR |
|---|---:|---:|---:|---:|---:|
| Sprite at 6 px/frame | 99.00 | 0.065 | 0.00 | 26.54 | 11.64 |
| Sprite at 12 px/frame | 44.60 | 0.071 | 0.00 | 26.54 | 11.76 |
| Gray bar on rows 28–36 | 51.77 | 0.063 | 0.04 | 22.65 | 12.26 |
| Second sprite appears at frame 24 | 52.42 | 0.065 | 0.04 | 22.65 | 11.62 |
| Scene cut at frame 24 | 27.00 | 0.084 | 0.00 | 16.05 | 12.11 |
| Noise σ = 0.08 | 22.61 | 0.143 | 1.00 | 1.35 | 13.59 |
| Half-pixel sprite motion | 53.83 | 0.063 | 0.35 | 22.66 | 11.60 |
| Static background | 99.00 | 0.035 | 0.00 | 32.00 | 99.00 |
| 193 frames | 99.00 | 0.051 | 0.00 | 16.05 | 11.70 |

12 px/frame is outside the ±8 search. PSNR falls from the cap to 44.6 dB and the sprite is still in the thumbnails, so this case does not miss the 28 dB bar. The scene cut does: 27.0 dB. Noise does: 22.6 dB, and the token ratio rises to 0.143. Under that noise the uniform RMSE also falls to 1.35 px, because random patches now contain red-looking pixels. The probe is no longer a clean tracker there. The gray bar does not hide the sprite during the scored frames (33–48): on seed 0 the sprite has already bounced to rows 43–58. The 51.8 dB figure still includes the frames when the bar overwrote the scroll. A static background lets the no-warp codec match 99 dB; the warp is what the scrolling clips need. The 193-frame clip stays at the cap, ratio 0.051, 131 frames/s on this machine.

## What this does not claim

The 18× FLOP ratio, the 90.8% extrapolated tracking, the 126 fps H100 selection rate, the 71.3% RoboMME score, and the 84.43 VBench total are quoted above and were not re-run. A CPU frame rate on 64×64 noise is not the paper's 100+ fps. This toy does not train a video model, does not run a VAE, and does not store a learned scale embedding. Official code was not copied because none was released.

## Licences

App harness: **MIT** (`LICENSE`). FastGen is Apache-2.0 and is not included. No paper figures are copied.
