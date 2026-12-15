| cell | base | SFT | lineage FLOPs (ledger) | arithmetic | gsm8k_easy | python_math | mbpp_easy | math | code | **final** [95% CI] | valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 1745 | 85 | 7.4247e+17 | 0.5 (1/200) | 3.4 (5/147) | 19.5 (39/200) | 0.0 (0/91) | 1.95 | 9.75 | **5.85** [4.34, 7.48] | yes |
| B | 2000 | 85 | 8.4593e+17 | 1.5 (3/200) | 6.8 (10/147) | 22.0 (44/200) | 1.1 (1/91) | 4.15 | 11.55 | **7.85** [6.04, 9.76] | yes |
| C | 1745 | 340 | 8.4593e+17 | 2.0 (4/200) | 4.1 (6/147) | 21.5 (43/200) | 2.2 (2/91) | 3.04 | 11.85 | **7.44** [5.68, 9.41] | yes |
| D | 2000 | 340 | 9.4939e+17 | 0.5 (1/200) | 6.1 (9/147) | 20.5 (41/200) | 2.2 (2/91) | 3.31 | 11.35 | **7.33** [5.48, 9.29] | yes |

Best exploration cell (highest official score among valid cells, then lower lineage FLOPs, then cell ID): **B** -- the reference the final run must beat besides the baseline (8.87).
