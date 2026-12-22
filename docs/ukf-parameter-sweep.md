# UKF Parameter Sweep

How combinations of the UKF noise parameters were compared, and what came out best. The script that ran the
comparison is not part of the repository.

## Method

Every combination of a grid of `process_noise_std`, `process_noise_vel_std` and `velocity_half_life_s` was tracked
on the same 10 s of one sequence, each with a child tracker config of its own, and ranked by

    score = |NIS/dof - 1| + 0.5 * (tracking_lost_pct / 100) + log10_cond_penalty

NIS, condition number, inlier count and lost frames come from `tracking_results` in the session database.

## Score interpretation

**Lower score is better.** A perfectly consistent filter (NIS/dof = 1.0, no lost
frames, low condition number) scores ≈ 0.

- `|NIS/dof − 1|`: filter consistency. NIS/dof > 1 → overconfident (noise
  underestimated). NIS/dof < 1 → underconfident.
- `0.5 * (tracking_lost_pct / 100)`: penalty for lost frames.
- `log10_cond_penalty`: penalty when covariance condition number exceeds 10⁶
  (`max(0, (log10(cond_p95) - 6) * 0.05)`).

## Results — 2026-03-26, teacup session

**Session:** `20260322-teacup-exc2`
**Fixed:** `measurement_noise_std=60`, `outlier_threshold=4`
**Grid:** 27 combinations (3×3×3), time window 0–10 s

| process_noise_std | process_noise_vel_std | velocity_half_life_s | NIS/dof | cond_p95 | avg_inliers | lost% | score |
|------------------:|----------------------:|---------------------:|--------:|---------:|------------:|------:|------:|
| 0.1 | 0.5 | 0.25 | 1.43 | 3.1e6 | 197 | 0 | **0.457** |
| 0.1 | 0.2 | 0.25 | 1.42 | 6.1e6 | 219 | 0 | 0.459 |
| 0.1 | 0.2 | 1.0  | 1.41 | 3.4e7 | 219 | 0 | 0.491 |
| 0.1 | 1.0 | 0.25 | 1.49 | 6.7e6 | 222 | 0 | 0.527 |
| 0.2 | 1.0 | 0.25 | 1.59 | 1.9e6 | 188 | 0 | 0.600 |
| 0.2 | 0.2 | 0.25 | 1.55 | 1.2e7 | 157 | 0 | 0.602 |
| 0.05 | 1.0 | 0.25 | 1.56 | 9.4e6 | 215 | 0 | 0.608 |

**Recommended config:** `process_noise_std=0.1`, `process_noise_vel_std=0.5`,
`velocity_half_life_s=0.25`, `measurement_noise_std=60`, `outlier_threshold=4`.

### Observations

- `velocity_half_life_s=0.25` consistently outperforms longer half-lives — shorter
  damping keeps condition numbers 5–10× lower (3–6×10⁶ vs 3×10⁷+).
- `process_noise_std=0.1` is the sweet spot; 0.05 and 0.2 both score worse.
- NIS/dof is 1.4–1.7 across **all** parameter combinations, suggesting a
  systematic filter overconfidence. Likely cause: `measurement_noise_std=60` is
  still slightly too small for this session's actual reprojection noise.
  A follow-up sweep over `measurement_noise_std` (80, 100, 120) is warranted.
- 0% tracking lost on the 10 s window for all 27 combinations.
