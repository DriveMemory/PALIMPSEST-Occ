# From archived records to the paper

Run `python scripts/verify_all_results.py` from the checkout. The driver checks all 105 files against the packaged SHA-256 manifest, runs the eight archived scripts in a disposable directory and exports `table_values.csv`, audit summaries and Figures 7 and 9. No inputs are downloaded. Use `--output ../paper-check` to choose a fresh directory.

`scripts/tables.py` reads records in the order used for each table. `scripts/display.json` contains only the displayed numbers from the table bodies, with trailing zeros retained to specify precision. In `table_values.csv`, positions count numbers from left to right within a data row, including interval endpoints, counts and timings. They skip row labels, headers and dashes. Table I reports half the unrounded interval width, while S8 reports both endpoints. Reading the two rounded endpoints back into Table I can introduce rounding errors.

## Interpretation

- `pre_patch` is the current estimate before restoring observations. `redecoded` is the causal decode of the new state and is the default readout.
- Occupancy IoU pools the binary intersections and unions over eligible frames within a scene. Semantic mIoU uses nonempty class unions. FF is false free on occupied changed sites and FO is false occupied on free changed sites. Smaller error rates are better.
- An event must have at least 50 camera-valid changed voxels in one frame. The controlled evaluation mask stays fixed even for camera input. Never replace an undefined metric with zero.
- Aggregate paired differences over valid seeds within each scene, then give each eligible scene equal weight. Development and confirmation have 49 and 99 eligible scenes for changed IoU and 48 and 95 for FO. Forecast rules depend on the comparison.
- The supplied calculations use seed 2026 and the original 1,000 or 50,000 draws. They do not correct for multiple comparisons or prior scene reuse. The placement bootstrap preserves the archived row order. Repeated references to the same trajectory do not add independent evidence.

## Table index

Names below are stems in [results](../results/) with `.csv` omitted. The script column identifies the principal check in addition to `tables.py`. A row based on an extract or summary can be checked for consistency but cannot supply missing per-scene observations.

| Table | Records and selection | Check |
|---|---|---|
| I | Development `T13b_abs`, `T18_abs`, `T18_DE_abs`, `T22_N3_absolute_metrics` and `T66_summary_metrics`. Use A1 and the Direct+CV semantic score from T66. Confirmation `T14_abs`. Use `timing_sources` for both. | `check_evidence.py`, `check_anchor.py`, `check_coverage.py` |
| II | `T16_abs`, `T18_DE_abs` (light and heavy), `T22c_absolute_metrics` (gt and pred), written state | `check_evidence.py` and summary checks |
| III | `T18_F_pairs`, HYB2 minus M1_post, all three seeds per metric and horizon | `strategy_contrasts.py` |
| S1 | `supp_table4_diagnostics_both_stages` and `supp_diagnostic_*` details | Historical display extract |
| S2 | `T22c_absolute_metrics`, both stages, identical input domains. Paired rows in `T22c_paired_comparisons` and `T22c_pred_minus_gt` | `check_evidence.py`, `sensitivity.py` |
| S3 | `strength_scan_existing`, rolling C3 minus C1 | Summary, separate from a fixed-history edit |
| S4 | `T24_S1_paired_comparisons`, before and after restoration | `check_evidence.py` |
| S5 | `T24_S1_absolute_metrics`, five current endpoints | `T24_S1_scene_seed_metrics` |
| S6 | Same absolute file, `future_all_*` and `future_dynamic_*` | `T24_S1_scene_seed_metrics` |
| S7 | `T24_S1_paired_comparisons`, written-state semantic and forecast tradeoffs | `check_evidence.py` |
| S8 | Table I sources, original lower and upper bounds, with `timing_sources` | `check_anchor.py`, `check_coverage.py` |
| S9 | `regional_future_absolute_v5` and `T18_F_pairs`, three paired seeds | `strategy_contrasts.py` |
| S10 | `T34_absolute_metrics`, `pre_patch` | `T34_scene_seed_metrics` |
| S11 | `T34_paired_comparisons`, `pre_patch`, post minus each control | `check_evidence.py` |
| S12 | `T34_absolute_metrics`, `redecoded` | `T34_scene_seed_metrics` |
| S13 | `T34_paired_comparisons`, `redecoded`, post minus each control | `check_evidence.py` |
| S14 | `T13b_branch_label_counts` and `T14_branch_label_counts` with frame totals, plus `T66_branch_routing_counts`. Transpose candidate-first matrices. | `check_evidence.py`, `check_anchor.py` |
| S15 | `T24_scene_gains` and `T24_event_sensitivity`, pooled and event-equal losses | `sensitivity.py` |
| S16 | `T14_scene_seed_metrics`, strict joint thresholds on written-state differences | `sensitivity.py` |
| S17 | `T66_summary_metrics` and `T66_paired_vs_hyb2`, full minus bypass, including W/T/L | `check_anchor.py` |
| S18 | `T66_timings_summary`, groups HYB2_all and A1_all, seconds to ms | `check_anchor.py` checks summary bounds, not individual frame times |
| S19 | `strategy_contrasts`, paired difference of denoising increments before rounding | `strategy_contrasts.py` |
| S20 | `T67_causal_summary_metrics`, `T67_causal_vs_oracle_paired`, `T67_causal_paired_comparisons` | `check_pose.py`, `check_readings.py` |
| S21 | `T67_causal_interaction_effects`, `T67_causal_washout_summary` (pooled) | `check_pose.py`, `check_readings.py` |
| S22 | `T67_causal_regional_future_paired`, `complete3`, direct and compensated | `check_pose.py`, `check_coverage.py` |

## Figure index

| Figure | Numerical source or scope |
|---|---|
| 1 | Table I and `T14_pairs` for the summary. Dataset example excluded. |
| 2 | Algorithm 1 overview. See `palimpsest/online.py`. |
| 3 | `T24_scene_gains`, `joint_gain` and `T24_noise_strength_table`. Normalize within target mode. The single-frame crop is excluded. |
| 4 | Table I development rows, `T18_abs` references and `T66_summary_metrics` for the bypass. |
| 5 | Source selection, tracker and writeback schematics. See `palimpsest/core`. |
| 6 | Table II robustness sources, `T18_DE_pairs` and `T22c_pred_minus_gt`. |
| 7 | `reproduce.py` plots `T34_paired_comparisons` for written-state placement. |
| 8 | Selected qualitative views require the underlying data and are excluded. |
| 9 | `reproduce.py` uses `T14_scene_seed_metrics` and `T34_scene_seed_metrics`. All four regenerated `joint_*.csv` files are compared against the archive. |
| S1 | `T67_causal_interaction_effects` and `T67_causal_regional_future_paired`. Use `pose_readings` for the sampled lines and `forecast_scope` for coverage. |

Only Figures 7 and 9 have standalone redraw scripts in the numerical supplement. The other entries identify evidence or explain why a visual is unavailable. See [the numerical supplement](../results/README.md) for field definitions. Of 630 pose forecast comparisons, 504 have paired keys and 126 have only summary evidence. All 19 used in S22 have paired keys. The driver checks the archived aggregate-only comparisons for consistency without manufacturing new resamples.
