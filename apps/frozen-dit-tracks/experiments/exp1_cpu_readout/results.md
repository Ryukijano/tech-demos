# exp1_cpu_readout

Status: **PASS**. Metric: TAP-Vid first $\delta^x_{avg}$ and average Jaccard on a 0–100 scale.
The mean is unweighted over the 9 clips. Breakpoints are not in the status.

Selection on 20 clips chose beta 4.0 and visibility `raw` threshold `0.19`.

| Clip | δ readout | δ argmax | δ rounded | δ static | AJ | OA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 translate | 75.56 | 34.00 | 36.00 | 8.00 | 69.56 | 100.00 |
| s0 bounce | 66.89 | 34.22 | 36.00 | 5.33 | 58.20 | 97.78 |
| s0 occlude | 64.33 | 30.33 | 30.33 | 11.00 | 54.50 | 94.44 |
| s1 translate | 78.44 | 35.78 | 35.56 | 7.33 | 73.09 | 100.00 |
| s1 bounce | 77.11 | 38.00 | 39.33 | 4.22 | 69.92 | 98.89 |
| s1 occlude | 73.67 | 41.67 | 41.67 | 9.67 | 57.15 | 88.89 |
| s2 translate | 72.67 | 36.00 | 36.00 | 8.44 | 66.58 | 100.00 |
| s2 bounce | 71.33 | 37.56 | 38.00 | 4.44 | 64.67 | 100.00 |
| s2 occlude | 70.33 | 36.00 | 36.33 | 8.67 | 58.00 | 91.11 |

Mean δ readout 72.26 ± 4.62. AJ 63.52 ± 6.71.

