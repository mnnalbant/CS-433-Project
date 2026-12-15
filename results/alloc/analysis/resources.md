# Compute and resources

## Official (inherited ledgers of the terminal checkpoints)

| cell | C_pretrain | C_SFT | C_RL | C_total | % of B |
|---|---:|---:|---:|---:|---:|
| A | 7.0798e+17 | 3.4486e+16 | 0 | 7.4247e+17 | 24.75% |
| B | 8.1144e+17 | 3.4486e+16 | 0 | 8.4593e+17 | 28.20% |
| C | 7.0798e+17 | 1.3795e+17 | 0 | 8.4593e+17 | 28.20% |
| D | 8.1144e+17 | 1.3795e+17 | 0 | 9.4939e+17 | 31.65% |

## Physical training spend (journal)

- matrix jobs (incl. retries/replays): 1.8643e+18
- probes: 2.0292e+15
- final run (physical, incl. replays): 0.0000e+00
- recorded external: 0.0000e+00
- **total exploration compute (not counted toward B): 1.8663e+18**
- beyond the written exploration plan (retries/replays): 0.0000e+00

## Attempts

| job | attempt | status | start | charged steps | wall s | peak MiB | tok/s | GPU |
|---|---|---|---:|---:|---:|---:|---:|---|
| base_b1745 | base_b1745-1-176afc | completed | 0 | 1745 | 6460 | 9446.36 | 147763 | NVIDIA L40S |
| sft_A | sft_A-1-6026dc | completed | 0 | 85 | 358 | 9453.27 | 149831 | NVIDIA L40S |
| sft_C | sft_C-1-e18680 | completed | 0 | 340 | 1273 | 9453.27 | 149210 | NVIDIA L40S |
| base_b2000 | base_b2000-1-bc60e7 | completed | 0 | 2000 | 7349 | 9447.24 | 148239 | NVIDIA L40S |
| sft_B | sft_B-1-e61fa4 | completed | 0 | 85 | 336 | 9453.27 | 149633 | NVIDIA L40S |
| sft_D | sft_D-1-bf14d9 | completed | 0 | 340 | 1270 | 9453.27 | 149752 | NVIDIA L40S |

## Not charged: data preparation and evaluation

- {'what': 'prepare_data + tok_train (CPU, not charged)', 'data_seconds': 7621, 'tokenizer_seconds': 44, 'at': '2026-12-09T01:00:29+00:00', 'host': 'kl008:2846285', 'data_dir_gib': 28.01}
- {'what': 'evaluation of A (not charged)', 'wall_seconds': 43, 'at': '2026-12-09T05:55:57+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of B (not charged)', 'wall_seconds': 61, 'at': '2026-12-09T05:56:58+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of C (not charged)', 'wall_seconds': 54, 'at': '2026-12-09T05:57:52+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of D (not charged)', 'wall_seconds': 36, 'at': '2026-12-09T05:58:28+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of base_b1745 (not charged)', 'wall_seconds': 73, 'at': '2026-12-09T05:59:42+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of base_b2000 (not charged)', 'wall_seconds': 73, 'at': '2026-12-09T06:00:55+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of C@85 (not charged)', 'wall_seconds': 67, 'at': '2026-12-09T06:02:02+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of C@170 (not charged)', 'wall_seconds': 59, 'at': '2026-12-09T06:03:01+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of C@255 (not charged)', 'wall_seconds': 57, 'at': '2026-12-09T06:03:58+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of D@85 (not charged)', 'wall_seconds': 44, 'at': '2026-12-09T06:04:42+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of D@170 (not charged)', 'wall_seconds': 41, 'at': '2026-12-09T06:05:23+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
- {'what': 'evaluation of D@255 (not charged)', 'wall_seconds': 76, 'at': '2026-12-09T06:06:39+00:00', 'host': 'kl008:3412834', 'max_problems': -1}
