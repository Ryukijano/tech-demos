# exp1_cpu_grasp — FAIL

ADE is the mean Euclidean error of the object centre over frames 1–16.
The gate uses the unweighted mean of the three seed means.
Paper percentages are not re-measured.

| Seed | Failure static | Failure success | Failure mix | Failure failures-only | Unseen success | Unseen mix | Holding success | Holding failures-only |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0300 | 0.0506 | 0.0409 | 0.0351 | 0.0491 | 0.0633 | 0.0036 | 0.0465 |
| 1 | 0.0287 | 0.0562 | 0.0391 | 0.0353 | 0.0494 | 0.0617 | 0.0051 | 0.0585 |
| 2 | 0.0302 | 0.0458 | 0.0374 | 0.0383 | 0.0392 | 0.0556 | 0.0051 | 0.0491 |

Mean failure ADE static = 0.0296 m.
Mean failure ADE success-only = 0.0509 m.
Mean failure ADE success+failure = 0.0391 m.
Success-only vs static absolute gap = 0.716 (bar ≤ 0.15; signed (static-success)/static = -0.716).
Mix vs success-only on seen push/slip = 0.231 (bar ≥ 0.25).
Mix vs success-only on unseen push/slip = -0.311 (bar ≥ 0.25).
Complementary probe: supported.
