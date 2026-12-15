## Free ablations (evaluation only, no training FLOPs)

| checkpoint | arithmetic | gsm8k_easy | python_math | mbpp_easy | math | code | final [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_b1745 | 2.5 | 3.4 | 0.0 | 0.0 | 2.95 | 0.00 | 1.48 [0.64, 2.44] |
| base_b2000 | 2.5 | 1.4 | 0.0 | 0.0 | 1.93 | 0.00 | 0.97 [0.30, 1.73] |
| C@85 | 1.0 | 3.4 | 13.5 | 1.1 | 2.20 | 7.30 | 4.75 [3.27, 6.34] |
| C@170 | 0.5 | 9.5 | 23.0 | 0.0 | 5.01 | 11.50 | 8.26 [6.38, 10.19] |
| C@255 | 2.0 | 8.2 | 23.0 | 1.1 | 5.08 | 12.05 | 8.57 [6.66, 10.61] |
| D@85 | 1.0 | 3.4 | 17.0 | 2.2 | 2.20 | 9.60 | 5.90 [4.24, 7.69] |
| D@170 | 2.0 | 4.8 | 20.0 | 3.3 | 3.38 | 11.65 | 7.51 [5.63, 9.50] |
| D@255 | 0.5 | 4.1 | 28.5 | 0.0 | 2.29 | 14.25 | 8.27 [6.57, 10.10] |

| ablation contrast | meaning | Δ final (points) [95% CI] |
|---|---|---:|
| A - base_b1745 | what 85 SFT steps add on base 1745 | +4.38 [+2.66, +6.14] |
| B - base_b2000 | what 85 SFT steps add on base 2000 | +6.89 [+4.95, +8.89] |
| C@85 - A | 85 SFT steps, same parent: mid-schedule (no warmdown) vs complete schedule | -1.10 [-3.23, +1.05] |
| D@85 - B | 85 SFT steps, same parent: mid-schedule (no warmdown) vs complete schedule | -1.95 [-4.08, +0.20] |

Intermediate checkpoints of C and D are not candidates for submission (a mid-schedule checkpoint is a different treatment from a complete schedule); they only show how the score evolves along SFT.
