## Time cost next to FLOP cost

GPU model(s): NVIDIA L40S; 1 GPU(s) per job.

| job | steps | steady s/step | clean train time | measured train time (all attempts) | wall (all attempts) | overhead | MFU % | attempts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_b1745 | 1745 | 3.548 | 103.2 min | 103.6 min | 107.7 min | 4.0 min | 31.59 | 1 |
| sft_A | 85 | 3.499 | 5.0 min | 5.3 min | 6.0 min | 0.7 min | 32.03 | 1 |
| sft_C | 340 | 3.514 | 19.9 min | 19.9 min | 21.2 min | 1.3 min | 31.9 | 1 |
| base_b2000 | 2000 | 3.537 | 117.9 min | 118.1 min | 122.5 min | 4.4 min | 31.69 | 1 |
| sft_B | 85 | 3.504 | 5.0 min | 5.0 min | 5.6 min | 0.6 min | 31.99 | 1 |
| sft_D | 340 | 3.501 | 19.8 min | 19.9 min | 21.2 min | 1.3 min | 32.01 | 1 |

| stage | s per 1e17 FLOPs (steady) | achieved TFLOP/s per GPU | MFU % | median overhead per job |
|---|---:|---:|---:|---:|
| pretraining | 873 s | 115 | 31.6 | 4.2 min |
| SFT | 863 s | 116 | 32.0 | 1.0 min |

| cell | FLOPs (lineage) | clean GPU-h (lineage) | wall GPU-h (lineage) |
|---|---:|---:|---:|
| A | 7.4247e+17 | 1.80 | 1.89 |
| B | 8.4593e+17 | 2.05 | 2.13 |
| C | 8.4593e+17 | 2.05 | 2.15 |
| D | 9.4939e+17 | 2.30 | 2.39 |

| contrast | Δ final (points) | Δ FLOPs | Δ clean GPU-h | gain per 1e17 FLOPs | gain per clean GPU-h |
|---|---:|---:|---:|---:|---:|
| B-A | +2.00 | 1.035e+17 | +0.25 | +1.93 | +8.16 |
| C-A | +1.59 | 1.035e+17 | +0.25 | +1.54 | +6.40 |
| B-C | +0.41 | 0.000e+00 | -0.00 | - | - |
| D-B | -0.52 | 1.035e+17 | +0.25 | -0.50 | -2.10 |
| D-C | -0.11 | 1.035e+17 | +0.24 | -0.11 | -0.47 |
| D-A | +1.48 | 2.069e+17 | +0.49 | +0.72 | +3.00 |
| (D-B)-(C-A) | -2.11 | - | - | - | - |

Clean time = steps x steady-state step time of the completed attempt (no compile, no replays); wall time includes startup, checkpoint I/O, in-training validation and every failed attempt. Shared bases are counted in each lineage, like their FLOPs.
