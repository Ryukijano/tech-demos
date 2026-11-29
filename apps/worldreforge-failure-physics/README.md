# worldreforge-failure-physics

CPU-only clear experiment on the failure-data claim in **WorldReforge** (Zhao, Liu, Zhang, Li, Huang, Zhao, Shi, Zhang, Chen & Shen, arXiv:2611.33925). Found via a bookmarked X post by [@xiaoanlab](https://x.com/xiaoanlab/status/2126321394757877768). That post was **not** fetched. The claims below were checked on the [paper HTML](https://arxiv.org/html/2611.33925), the [project page](https://aim-uofa.github.io/WorldReforge/), and the [repository README](https://github.com/aim-uofa/WorldReforge). Upstream code is **Apache-2.0**. Nothing from that repo is vendored. This directory is a clean-room analogue. See `NOTICE`.

The still and the clip are written by `./run_all.sh` under `artifacts/`.

## What the paper reports

Robot world models are trained mostly on successful demonstrations. Off the happy path — a grasp that is off-centre, rotated, or closed at the wrong time — the object is pushed, tilted, or slips, and the predictors keep it near the first frame.

On their simulated evaluation, five pretrained action-conditioned models have object-motion error at most **10.4%** lower than a static baseline that copies the first frame, and two are worse (Table 1). Static object ADE is **9.38** px. Cosmos3 Edge pretrained is **8.40** px, which is that 10.4% gap. DreamDojo **9.57** and LingBot-VA **9.60** are worse than static. Cosmos3 Nano pretrained is **9.07** px.

The Reforge set is built by perturbing reference grasps in position, orientation, and closure timing, and recording the push, slip, or failed pickup with ground-truth object pose. It has **62,425** trajectories across **106** assets: **62,125** simulated trajectories from **96** assets, of which **13,577** are failure-related, plus **300** real failure trajectories. Post-training uses **25.6k** segments, nearly half of them failures.

On Cosmos3 Nano, WorldReforge (that data, plus Interaction Alignment and Surface Correspondence) reduces object ADE by **28.2%** overall (**9.07 → 6.51** px) and by **35.0%** on unseen assets (**9.86 → 6.41** px, Table 2). Reforge data alone, without those two losses, is a **24.9%** drop (**9.07 → 6.81**). Section 5.2 says failed contact and successful holding teach complementary physics: adding contracted-gripper contact cuts object ADE on that group from **12.78** to **10.48** px (**18.0%**), while success-only training is the best teacher of a maintained grasp. Those figures are quoted, not re-run.

## Hypothesis

On a planar two-finger gripper and a free box, a small action-conditioned residual model trained only on successful grasps stays within 15% of a copy-first-frame baseline on held-out push and slip rollouts, whether it is slightly better or slightly worse. The same model, trained on an equal number of trajectories that mix those successes with position, orientation, and closure-timing failures, cuts object-centre trajectory error by at least 25% relative to the success-only model, both on seen boxes and on unseen disks. Seeds 0, 1 and 2.

This does not test Interaction Alignment, Surface Correspondence, or Cosmos3.

## Status

The pass rule is fixed in `experiments/exp1_cpu_grasp/config.yaml` before the official run. `src/analyze.py` writes `status.json` from that rule. The measured table is added in the commit that records the run. Until that file exists, there is no status.

**PASS** needs every row below. **PARTIAL** if the absolute static gap is at most 30%, both reductions are at least 10%, and at least one reduction reaches 25%. **FAIL** otherwise. The complementary comparison and the breakpoints are not part of the rule.

| Check (fixed before the run) | Threshold |
|---|---|
| Success-only vs static on seen push/slip, \(\lvert\mathrm{ADE}_\mathrm{static}-\mathrm{ADE}_\mathrm{success}\rvert/\mathrm{ADE}_\mathrm{static}\) | ≤ 0.15 |
| Success+failure vs success-only on seen push/slip | ≥ 0.25 lower |
| Success+failure vs success-only on unseen-disk push/slip | ≥ 0.25 lower |

The 15% band is a little looser than the paper's pretrained models, which sit between 10.4% below static and about 2% above it. The partial band is 30%. The 25% bars sit under the paper's 28.2% overall and 35.0% unseen WorldReforge reductions, and next to the 24.9% reduction from Reforge data alone. They compare two diets at a matched trajectory count. They are not a Cosmos3 measurement.

## Experiment (`experiments/exp1_cpu_grasp/`)

- **Scene.** A kinematic two-finger gripper and a free box or disk on a plane. Contact is a capped spring-damper plus Coulomb friction, integrated with semi-implicit Euler at 2 ms and recorded every 50 ms. A grasp locks the object to the wrist only when both contacts push from opposite sides, the object is centred, the jaw is at a pinch opening, and a box is aligned with the wrist. Mass and friction are not given to the model. Half-extents are, because size would be visible.
- **Diets.** 192 trajectories and 800 Adam steps for each model. Success-only is 192 holds. Failures-only is 192 commanded perturbations, stratified across position, orientation, early close, and late close. The mix is 96 and 96. Late closes usually miss and are kept in training because a failed pickup is part of the paper's set. The gated eval drops them: a miss has almost no object motion, so the static copy is already right.
- **Eval.** Open-loop rollout for 16 frames (0.80 s), conditioned on the recorded gripper motion. ADE is the mean Euclidean error of the object centre over frames 1–16. The static baseline repeats frame 0. Seen eval is push and slip on the training boxes. Unseen eval is push and slip on two disks (different mass, radius, and friction). Holding eval is held-out successful grasps, reported for the complementary probe.
- **Model.** Residual MLP, 18→128→128→7, tanh, small output init. Multi-step (K=4) mean squared error on pose and a light velocity term. `status.json` records the parameter count from the run.
- **Pre-registration.** Thresholds were written before the official seeds. A physics probe checked that success holds and that position, orientation, and early close move the object. It did not set a threshold.
- **Seeds.** 0, 1, 2, in separate processes. NumPy vectorises the episodes inside each seed.
- **Machine.** Python 3, NumPy, Matplotlib. No MuJoCo and no GPU.

## Breakpoints

Seed 0, not part of the PASS rule. Written to `breakpoints.md` after the run.

- **Failure fraction** of a matched 192-trajectory budget: 0, 0.10, 0.25, 0.50, 0.75, 1. Retrained for 400 steps, so the zero-fraction row is not the official success-only model.
- **Perturbation scale** 0.25× through 3× on the frozen seed-0 models. Very small offsets stop being pushes. Very large offsets miss the object.
- **Horizon** 1, 4, 8, 16, and 23 frames. Error should grow with the horizon.

## Run (CPU)

```bash
cd apps/worldreforge-failure-physics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
# python src/run_experiment.py --probe   # label yields, no training
# python src/run_experiment.py --smoke   # gradient check and a 3-step fit
```

The still is `artifacts/worldreforge-failure-physics.png`. The clip is the MP4 next to it (and a GIF). Both are matplotlib drawings of the recorded rollout, the success-only prediction, and the success+failure prediction.

Cosmos3 Nano inference is not this experiment. `notebooks/cosmos3_eval_stub.ipynb` points at the official GPU script and stops. Running it needs a GPU budget, which this demo does not spend.

## Caveats

- **Not a video world model.** The state is a 7-vector. The paper's ADE is in pixels on wrist and shoulder views, tracked by CoTracker for 16 frames. The 16-frame horizon is the analogy. The pixel numbers are not reproduced.
- **Not Interaction Alignment or Surface Correspondence.** Those losses are why WorldReforge beats Reforge-data post-training by a further few percent (object ADE 6.81 → 6.51 on Cosmos3 Nano). This toy only varies the training diet.
- **The hold is a constraint.** Opposing, centred, aligned contacts snap the object to the wrist. That stands in for force closure. It is not a measured finger torque.
- **Orientation on a disk is a weak failure.** A round object has no face to misalign, so a centred rotated jaw can still pinch it. Unseen failures are whatever push and slip the position, orientation, and early-close commands actually produce.
- **No real-robot claim.** DROID PSNR, Reforge-Real, and the 43.3% response-difference reduction are the paper's.
- Upstream Apache-2.0 code was **not** copied into this directory.

## Licences

- This directory: **MIT** (`LICENSE`). The sources are original.
- WorldReforge (Zhao, Liu, and the WorldReforge authors): **Apache-2.0**. Not vendored.
- No MuJoCo dependency. The contact model is local NumPy.
