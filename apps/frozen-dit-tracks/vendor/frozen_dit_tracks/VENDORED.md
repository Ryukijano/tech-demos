# Vendored files

From [luca-scharr/frozen-dit-tracks](https://github.com/luca-scharr/frozen-dit-tracks)
at commit `5583b8f58e7510e53ea57db295cc0ac8e32a39f6` (the `main` tree this demo
was checked against). Licence: MIT, copyright 2026 Luca Scharr and Paolo Favaro.
The licence text is `LICENSE` in this directory.

| File | Upstream path | sha256 | Notes |
| --- | --- | --- | --- |
| `tracker.py` | `frozen_dit_tracks/tracker.py` | `983bf235930f1cf3031d80f5126745a665a6199049e79d84f0ff8e9d7fb8a13c` | unmodified |
| `visibility.py` | `frozen_dit_tracks/visibility.py` | `96175d359ab5cbb1f8e6cc175ea0bf1d752d83655cf20e4f2203dcbd1ac51ded` | unmodified |

Not vendored:

- `frozen_dit_tracks/backbones.py` (downloads multi-GB DiT weights). The local
  `backbones.py` only defines `STRIDE = 16` and refuses `build_backbone`.
- `frozen_dit_tracks/tapvid_metrics.py` and the dataset loaders. That metrics
  file is Apache-2.0, copied by the authors from google-deepmind/tapnet. This
  demo scores with its own implementation of the published TAP-Vid definitions.
- `scripts/`, configs that name Hugging Face checkpoints, and the released
  prediction zip. No checkpoint is fetched.
