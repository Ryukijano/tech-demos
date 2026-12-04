# exp1_cpu_readout

Status: **PASS**. Metric: TAP-Vid first $\delta^x_{avg}$ and average Jaccard on a 0–100 scale.
The mean is unweighted over the 9 clips. Breakpoints are not in the status.

Selection on 20 clips chose beta 4.0 and visibility `median3` threshold `0.25`.

| Clip | δ readout | δ argmax | δ rounded | δ static | AJ | OA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 translate | 80.67 | 36.67 | 38.89 | 5.56 | 74.56 | 98.89 |
| s0 bounce | 76.67 | 34.67 | 36.44 | 4.89 | 69.49 | 98.89 |
| s0 occlude | 81.00 | 36.67 | 39.67 | 8.33 | 74.14 | 97.78 |
| s1 translate | 70.89 | 39.78 | 39.78 | 11.11 | 65.24 | 100.00 |
| s1 bounce | 68.00 | 41.11 | 41.11 | 6.44 | 61.24 | 100.00 |
| s1 occlude | 71.00 | 39.00 | 39.00 | 12.67 | 65.86 | 100.00 |
| s2 translate | 87.78 | 38.89 | 39.78 | 5.56 | 83.40 | 100.00 |
| s2 bounce | 84.22 | 38.89 | 38.89 | 4.89 | 77.95 | 100.00 |
| s2 occlude | 88.67 | 39.00 | 40.00 | 8.33 | 84.47 | 100.00 |

Mean δ readout 78.77 ± 7.59. AJ 72.93 ± 8.13.

