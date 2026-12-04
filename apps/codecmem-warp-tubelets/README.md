# codecmem-warp-tubelets

CPU toy of the **CodecMem** tubelet codec (Zhu, Liu, Berner, Sun, Shen, Huang, Li, Mazumdar, Karp, Liu, Turki, Wetzstein, Armeni, De Mello, and Trevithick, [arXiv:2612.04174](https://arxiv.org/abs/2612.04174)). To encode a window, the codec warps its own reconstruction of the previous frame with estimated flow and stores extra multi-scale tubelets only where that warp is still wrong.

Found via two bookmarked X posts, by [@liyuan_zz](https://x.com/liyuan_zz/status/2128526423971233955) and [@_akhaliq](https://x.com/_akhaliq/status/2128584209233228259). Neither post was fetched. The abstract, Table 1, Table 4, and the 28 dB quality gate were checked on the [paper HTML](https://arxiv.org/html/2612.04174) and the [project page](https://research.nvidia.com/labs/amri/projects/codecmem). No CodecMem code release is linked from either. FastGen is Apache-2.0 and is not vendored. This directory is a clean-room reading of Section 4.1 and Supplement A. See `NOTICE`.

## What the paper reports (quoted, not re-run)

On the long-context benchmark, CodecMem's inference cost is **0.32 PFLOPs** per chunk and dense attention's is **5.73 PFLOPs** (Table 1), which is the abstract's **18×**. CodecMem retrieval fg-PSNR is 21.15, tracking is 99.5% in distribution and **90.8%** past the training length (dense attention 85.2%), spatial PSNR is 19.97, average rank 1.5, KV cache 5.2 GB. Table 4, selection on one H100: the full codec is 25.45 dB at **126 fps**; storing motion and residuals instead drops to 22.53 dB. The project page also quotes 118 fps at 1024×576 and 126 fps at 640×544. The in-context pushing policy uses a quality gate of **28 dB**. RoboMME success is 71.3%. VBench total for the distilled model is 84.43. None of those runs are repeated here.

## Hypothesis (pre-registered)

On 64×64 scrolling grayscale-noise clips with a bouncing 5×5 sprite (49 frames, window of 4), seeds 0/1/2, three motions (horizontal, vertical, diagonal):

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

`./run_all.sh` runs the unit checks, seeds 0/1/2, the breakpoints, the figure, and the MP4. No GPU.

The Wan2.1 ladder is not run. `notebooks/codecmem_wan_colab.ipynb` refuses to download weights. That job needs NVIDIA GPUs of the class in Section 5.1 (16 GB300s for the 1.3B causal fine-tune; Table 4's 126 fps is one H100). A budget for it needs Gyanateet's approval.

After the run, from this directory:

```bash
python3 -m http.server 43134
```

Then open `http://127.0.0.1:43134/viewer/`.

## Status

The measured table is written by `./run_all.sh` into `experiments/exp1_cpu_tubelets/results.md` and `status.json`. This threshold commit does not contain those numbers.

## Breakpoints

Seed 0, not in the status: sprite motion of 6 px and of 12 px (the search radius is 8), a gray bar over the sprite, a second sprite that appears at frame 24, a scene cut, pixel noise of standard deviation 0.08, half-pixel motion, a static background, and a 193-frame clip. `breakpoints.md` is written by the run.

## What this does not claim

The 18× FLOP ratio, the 90.8% extrapolated tracking, the 126 fps H100 selection rate, the 71.3% RoboMME score, and the 84.43 VBench total are quoted above and were not re-run. A CPU frame rate on 64×64 noise is not the paper's 100+ fps. This toy does not train a video model, does not run a VAE, and does not store a learned scale embedding. Official code was not copied because none was released.

## Licences

App harness: **MIT** (`LICENSE`). FastGen is Apache-2.0 and is not included. No paper figures are copied.
