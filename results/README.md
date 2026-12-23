# PALIMPSEST | Numerical supplement

Read the paper and its supplement for masks, eligibility, uncertainty and scene reuse. The CSV files contain archived numerical outputs and reproducible summaries of those outputs. They omit the original sensor data and network weights. Values are stored before display rounding where available. The historical display extracts preserve their published precision.

## Finding the evidence

| Paper item | Files and filters |
|---|---|
| Figs. 1 and 4, Tables I and S8 | T14_abs and T14_pairs for confirmation, T13b and T18 for development, T22_N3 for explicit memory. T66 adds Hold+Anchor+CV to Fig. 4 and Tables I and S8, and supplies the Direct+CV development semantic score in the tables. T14_criteria gives the five prespecified comparisons. |
| Fig. 3 | T24_scene_gains and joint_gain for the paired ratio intervals. T24_gains_and_ratios for raw gain intervals, T24_noise_strength_table for the schedule and T24_full_minus_hidden for target comparisons. Use redecoded and normalize within target mode. The single-frame examples count individual voxels. T24_latent_MSE supplies all five strengths in Section XVII-C. Divide the hidden post-sampling mean by the matched control post-sampling mean to obtain the latent-error fraction. |
| Figs. 2 and 5 | Illustrations of the method using saved crops. Their operators follow the algorithm and are not additional measurements. |
| Fig. 7 and Tables S10 to S13 | T34_absolute_metrics, T34_paired_comparisons and T34_scene_seed_metrics. The post-sampling reference reuses the original outputs. |
| Fig. 6 and Tables II and S2 | T16 for COME, T18_DE for corruption and age, T22c for the matched camera-domain inputs. |
| Fig. 8 | Selected development examples documented in Appendix B. |
| Fig. 9 | joint_confirmation and joint_vs_PAL_pre_* from the written-state rows in T14 and T34. A strict positive difference is required on both axes. |
| Table S14 | T13b and T14 branch_label_counts, cross-checked against branch_frame_counts before motion. T66_branch_routing_counts for the bypass. |
| Timing | T14_HYB2_timing. Subtract prediction_s from total_s before computing each summary of residual time. |
| Tables III and S9 | regional_future_absolute_v5 and T18_F_pairs. Select the comparison against M1_post. Each paired contrast requires three common valid seeds in a scene at the requested horizon and metric. |
| Tables S1 and S3 | supp_table4_diagnostics_both_stages, other diagnostic extracts, and strength_scan_existing. The strength scan is a rolling comparison. |
| Tables S4 to S7 | T24_S1. These training scenes were separate from rule selection and had been used in DOME pretraining. |
| Table S15 | T24_scene_gains for the original pooling, T24_event_sensitivity for the event analysis. |
| Table S16 | T14_scene_seed_metrics, written state, complete paired seeds. |

## Current denoising control (main Section VI-D and Supplementary Appendix D)

| Evidence | Development files |
|---|---|
| Tables I, S8, S17 | T66_summary_metrics, T66_paired_vs_hyb2, T66_paired_vs_baselines |
| Table S14 | T66_branch_routing_counts. Matrix labels are **candidate first, held second** in the CSV. Transpose for the printed table. |
| Table S18 | T66_timings_summary. Use HYB2_all and A1_all. Time fields are seconds in the CSV and milliseconds in the table. |
| Forecasts | T66_regional_future_paired covers global and regional outcomes. Use all available common seed pairs in each scene. |
| Paired calculations | T66_scene_seed_metrics and T66_scene_paired_differences. Each difference in the second file is HYB2 minus A1 after averaging valid within-scene pairs. |
| Table S19 | strategy_contrasts uses the written-state fields in T66_scene_seed_metrics. For each scene, subtract the increment without selection (M1_post minus C1_post) from the increment with selection (HYB2 minus A1). |
| Forecast eligibility | forecast_eligibility compares complete triples and any common valid seed pairs using T18_F_scene_seed_metrics and T66_scene_seed_metrics. |
| Run keys | T66_run_index. Original SHA-256 values identify the 150 bypass records. The model records themselves are outside this numerical supplement. |

HYB2 is the frozen full method (A0). A1 is Hold+Anchor+CV. We compare the two rolling updates on the original masked ground-truth development inputs. A1 bypasses only current denoising. It still uses a diffusion forecast prior, the causal codec, source selection and post-sampling motion insertion. HYB2, C1_post, M1_post and NG_hold_cv reuse the existing development runs. The Direct+CV semantic score comes from the archived C1_post confusion matrices. The added control has no confirmation scores.

The primary comparison is HYB2 minus A1 on redecoded_changed_iou. For each contrast, subtract on common scene and seed keys. Average within scene and resample complete scene means with equal weight. Use sorted scene IDs and a fresh NumPy default_rng(2026) per contrast with 1,000 draws of the eligible scene set, with replacement, and linear percentiles at 2.5 and 97.5. All 49 eligible scenes have three pairs for the primary endpoint. Its mean is +0.6449519876 pp, which rounds to +0.645 pp [0.169, 1.084] in Section VI-D and Table S17. The 94.0% figure divides two changes in mean changed IoU relative to NG_hold_cv on these scenes. It describes the gain over a shared baseline. NA marks undefined scores, including scene-0919 for regional scores and scene-0777 for FO. W/T/L is oriented to the first method with lower FF and FO preferred. Both readouts come from the same trajectories.

Timing covers 4,356 updates per method. Tracking is nested in encoding and decoding. Subtract forecast duration within each update before taking quantiles. The first5_seed0 rows are a prespecified subset of 147 updates from scenes 0963, 0519, 0556, 0632 and 0919. The empty shared-worker rows describe an unobserved stratum. The full and bypass timings were collected separately under different GPU loads. These files contain timing summaries only.

## Event data and secondary checks

The 615 rows of T24_event_sensitivity are the 205 development events crossed with three seeds. Columns control, hidden and full are written-state changed-region IoUs in percent. Suffix 0 means zero strength and 02 means 0.2. Empty fields are undefined scores. The hidden voxel counts use the shared availability mask in T13b_branch_frame_counts matched by scene, frame and seed. Full-frame dropout corresponds to 640000 unavailable voxels. The six columns select 3690 existing records from the event archive (SHA-256 fddcaad43d32f7ee05fe81733a6d9e8f8d9c326f678eff9531099bc1f0e43545).

Appendix C uses 50000 paired resamples of sorted scenes, NumPy PCG64 seed 2026, with percentile limits. It compares the original scene-level pools with an average over complete events within each scene. The camera-source contrast is (PALIMPSEST minus Re-denoise+CV) with predictions minus the same gap with GT. Positive false occupancy means more ghosts. These secondary analyses leave the original comparison criteria unchanged.

The comparison in Table S19 is post hoc and uses the same paired 50,000-draw procedure as Appendix C. These exploratory intervals differ in purpose and resampling count from the prespecified 1,000-draw bypass comparison. The difference of increments is computed before rounding. The two forecast eligibility rules differ on 9 of 36 T18_F contrasts and 6 of 36 T66 contrasts. The published rows retain their respective original rules.

## Interpreting columns

- HYB2 or PAL_post denotes PALIMPSEST. PAL_raw denotes PALIMPSEST-M. C1 is Direct, C1_post is Direct+CV, NG_hold is Hold, NG_hold_cv is Hold+CV, C3 at strength 0.3 is Re-denoise, and M1_post is Re-denoise+CV. Appendix A gives further identifiers.
- pre_patch means before observation restoration. redecoded means after writeback and causal decoding. The paper uses the latter unless a different readout is identified.
- retained_iou and changed_iou are regional occupancy scores. stale_false_free and stale_false_occupied are error rates on changed sites. hidden_total_iou pools two eligible regions and differs from the current_hidden forecast domain.
- Absolute scores are percentages. Differences between percentages use percentage points. Signs follow the indicated method minus its comparator. For stale false occupancy a lower value is preferable. Ratios, latent errors, times and counts have their own units. Missing denominators do not yield zero scores.
- seed0, seed1 and seed2 denote the recorded seed-specific values or paired differences, as appropriate. The statistical unit is the scene. The nominal intervals do not adjust for multiple comparisons or previous evaluation on overlapping scenes.

## Reproduction

Run these commands from this directory with Python 3.10 or later and NumPy, Matplotlib and pandas installed.

    python check_evidence.py
    python reproduce.py
    python sensitivity.py
    python check_anchor.py
    python strategy_contrasts.py
    python check_pose.py
    python check_readings.py
    python check_coverage.py

The scripts write to a new subdirectory named reproduced by default. The first checks the sample counts, point estimates and both confidence limits of 672 archived comparisons against scene-by-seed data, plus routing counts and a timing summary. The second outputs the data in joint_gain.csv and joint_*.csv and draws Figs. 7 and 9. The script uses Arial if available and otherwise falls back to DejaVu Sans. The third script reads the archived records for Tables S15 and S16 and the other comparisons in Supplementary Appendix C. It saves sensitivity.json. The fourth script uses NumPy to verify the 93 indexed file digests and row counts, 126 absolute estimates, 84 paired contrasts, both interval limits, per-seed means, scene-level signs and routing counts. It writes reproduced/anchor_check.json. It checks timing summary bounds without reconstructing frame-level timings. The fifth script reproduces the 15 exploratory increments and differences, checks all 72 paired forecasts under their original rules and saves the bypass gain ratio, seed signs and leave-one-scene-out range to development_detail.json. The sixth checks the pose study as detailed below. The seventh checks the row-by-row source map against the archived estimates without resampling. It does not create new observations. The eighth verifies timing medians and forecast coverage. Run Python without the optimization flag so that assertions remain enabled. No script runs a world model. For the original comparisons, T34 retains the stored scene order for its bootstrap. The other five comparison sets use sorted scene IDs. All use 1,000 common-scene resamples with seed 2026 per contrast. Among the main figures, the normalized curves in Fig. 3(b) use 50,000 paired scene resamples for a ratio of means. These intervals include variation in the denominator. Counts in Fig. 9 and the extra routing and timing summaries are descriptive.

In Table S14 the first character of a two-letter code denotes the held prediction, the second denotes the candidate (revision or decoded anchor). F is free, S is a static class, and D is a dynamic class. In check_evidence.json the key FF therefore means agreement on free space. In the manuscript's error tables FF always means the false-free rate. Neither source prediction is a GT label.

## Observed-prefix poses (main Section VI-I and Supplementary Appendix E)

All files below carry the T67_ prefix except pose_protocol.json. The latter extracts the design fields and the 600 method, scene and seed keys from the archived protocol and gives its original SHA-256. The raw index includes the input key and record digest for each run without machine or job paths. Two additional perturbation checks are outside this sample.

The default condition O (oracle in the data) uses recorded future ego poses. Under C (causal in the data), both diffusion calls extrapolate the most recent body-frame motion. When a pose arrives the newest decoded prior is aligned to that pose before observation restoration. The contrast thus includes changes in conditioning, arrival alignment and subsequent histories. This development study uses masked ground truth. The camera and motion-placement tests use O.

| Question | Files and key fields |
|---|---|
| Which runs? | raw_index has 150 keys in each of PAL, ReD, Anchor and Wash. scene_seed_metrics pairs written-state and pre-restoration results with O. Hold is reused for the current state. O_PAL, O_ReD and O_Anchor correspond to HYB2, M1_post and A1 in the T66 files. |
| What changed for each method? | Table S20 uses causal_summary_metrics for absolute means, causal_vs_oracle_paired for C minus O and causal_paired_comparisons for within-C contrasts. ReD denotes Re-denoise+CV and Anchor denotes Hold+Anchor+CV. Rows in the published table use redecoded scores. |
| Did the gap change? | The one primary row in causal_interaction_effects has baseline ReD and metric retained_iou. Calculate (PAL minus ReD under C) minus (PAL minus ReD under O) within the same scene and seed before averaging. interaction_keys provides the matched gaps. The change in the gap is distinct from the change for PAL alone. Table S21 and Fig. S1(a) use this distinction. |
| How much of the edit survived? | causal_washout_summary with protocol pooled uses washout_scene_gains, the archived per-scene gains after pooling confusion counts within scene and seed. For each target divide the mean gain at 0.2 by the mean gain at 0, then subtract from 1 and multiply by 100. midpoint_values permits separate event-equal checks for all, partial and dropout. Per-event percentages cannot recover the pooled counts. |
| How sensitive were forecasts? | Table S22 and Fig. S1(b) use causal_regional_future_paired with rule complete3. For global_17class_{1,2,3} select left PAL and right O_PAL. The kind unaligned gives direct scores and compensated uses recorded future poses only for offline remapping. The extra 3 s comparisons use the same metric and rule with ReD versus O_ReD and Anchor versus O_Anchor. The lower block uses PAL and ReD under the same C policy. The global binary comparison in E-D uses global_iou_3. Summary rows marked common allow any common valid pair per scene. |
| Geometry and cost | pose_unique and causal_pose_error_stats describe distinct frame times. causal_alignment_coverage uses fractions. causal_timings_summary uses seconds and group all for reported medians. The alignment and tracking stages are nested. The residual excludes forecast time but the next update still needs its prior. |
| Source selection | causal_branch_routing_counts lists the candidate class first and held class second. Routes count decisions before motion insertion, even if labels agree. |

Use 1,000 paired draws of sorted scenes for ordinary comparisons and 50,000 shared draws for washout. Both use NumPy PCG64 seed 2026, equal scene weights and percentile limits. The test includes 50 development scenes, of which 49 contribute to retained and changed IoU and 48 to false occupancy. Fig. S1 and the tables use the archived floating-point values before rounding.

check_pose.py writes audit.json, verification.csv and key_checks.json in reproduced/pose. The script verifies 504 forecast comparisons. For 126 additional exploratory rows with kind intersection and right beginning O_, the original domain support indicators are unavailable. Only the archived summaries exist for that filter. They do not supply Table S22. Raw sensor images, model outputs, the complete set of pose timing traces and voxel masks are outside this archive.

## Timing and forecast coverage

Tables I and S8 report identical timings. In timing_sources.csv the key is split plus method_id. The published value is the median in seconds rounded to two decimal places. For eight cells, update_timings.csv contains 61,218 original per-update totals with scene, seed, and frame keys. The source digests identify the two archives from which those columns were selected. The HYB2 confirmation trace is in T14_HYB2_timing.csv. For the other eleven cells, read the archived total_s medians. A blank frame count means the source table does not supply it. These wall times include the forecast but exclude input perception. They are sensitive to GPU load.

Use forecast_scope.csv alongside T67_causal_regional_future_paired.csv. The csv_line field counts the header as line 1. Of 630 comparisons, 504 can be reconstructed on paired keys and 126 are retained as historical summaries. All 19 comparisons underlying Table S22 have paired keys. The extra global binary comparison in Appendix E-D uses line 72 (global_iou_3, unaligned, complete3, PAL minus ReD). Its interval is distinct from the global semantic interval. The timing and scope files add no new method runs or experimental observations.

## Reading individual numbers

The file pose_readings.csv contains 33 lookup rows for Section VI-I and Appendix E. The column csv_line counts from one including the header. It references the original unrounded estimates in the T67_ files. The point and endpoints refer to the direction in each row. C-O gap compares the two method gaps, C-O compares a method to itself, and C compares methods at fixed extrapolated poses. Unaligned and compensated denote direct and offline remapped forecast scoring. For washout, the policy column and method column name the pose condition and target. The reference column identifies the aggregation. Partial uses complete partial-mask events with equal weighting within each scene.

For the retention decrease of Re-denoise+CV, the lower signed endpoint in T67_causal_vs_oracle_paired.csv line 3 is -3.0294727459267676 pp. The positive magnitude rounds directly to 3.029 pp. The underlying record is unchanged.

## Provenance

The index lists data files, scopes, row counts and SHA-256 digests. The aliases file maps byte-identical tables to a single copy. Repeated references to the same baseline across different comparisons also refer to existing results. Do not pool such rows as independent runs. The earlier supp_table1, supp_table2 and supp_table3 extracts describe prior diagnostic studies, not the final PALIMPSEST confirmation comparison. The T22_N9 fixed-history files overlap the strength grid in T24 and are provided for provenance. The portable strength scan omits two machine-specific path columns and a historical display flag. It retains source digests, locators and every numerical field.
