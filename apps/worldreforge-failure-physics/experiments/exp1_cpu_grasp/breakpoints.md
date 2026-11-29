# Breakpoints

Seed 0 only. Not part of the PASS rule. Fraction retrains use the breakpoint step budget in `config.yaml`, which is shorter than the official 800 steps, so the fraction-0 row is not the official success-only number.

## Failure-data fraction

Matched trajectory count. Fraction is the share drawn from commanded perturbations (position, orientation, early close, late close).

| Fraction | Failure ADE (m) | Holding ADE (m) |
|---:|---:|---:|
| 0.00 | 0.0441 | 0.0047 |
| 0.10 | 0.0528 | 0.0171 |
| 0.25 | 0.0500 | 0.0189 |
| 0.50 | 0.0367 | 0.0286 |
| 0.75 | 0.0425 | 0.0322 |
| 1.00 | 0.0425 | 0.0611 |

## Perturbation scale

The frozen seed-0 success-only and success+failure models, on episodes regenerated at a scaled offset. `push/slip quota` is yes when the held-out filter found enough moving failures. Otherwise the row is every commanded episode at that scale, misses included.

| Scale | Quota | n | Static | Success-only | Mix |
|---:|:---:|---:|---:|---:|---:|
| 0.25 | yes | 36 | 0.0183 | 0.0306 | 0.0312 |
| 0.50 | yes | 36 | 0.0188 | 0.0401 | 0.0331 |
| 1.00 | yes | 36 | 0.0300 | 0.0536 | 0.0362 |
| 2.00 | yes | 36 | 0.0170 | 0.0581 | 0.0530 |
| 3.00 | no | 36 | 0.0176 | 0.0780 | 0.0583 |

## Horizon

Same seed-0 failure episodes. ADE through frame H.

| H | Static | Success-only | Mix |
|---:|---:|---:|---:|
| 1 | 0.0000 | 0.0090 | 0.0302 |
| 4 | 0.0000 | 0.0184 | 0.0341 |
| 8 | 0.0107 | 0.0318 | 0.0339 |
| 16 | 0.0300 | 0.0506 | 0.0409 |
| 23 | 0.0385 | 0.0657 | 0.0437 |
