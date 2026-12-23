# PALIMPSEST-Occ

**PALIMPSEST: Preserving Motion Corrections in Diffusion-Based Occupancy World Models for Autonomous Driving**

PALIMPSEST studies correction washout in frozen diffusion occupancy world models. It selects between held and revised labels, inserts motion templates after sampling, then restores observations before encoding the next state.

## Tier 1 · Verify the paper on CPU

No GPU, dataset or model packages are required. From a source checkout with Python 3.10 or later, install the dependencies once and run

```bash
python -m pip install -r requirements.txt
python scripts/verify_all_results.py
pytest tests/
```

The verification step took **under one minute** in the tested CPU environment. It checks all 105 files in the numerical supplement, runs eight numerical scripts on disposable copies and compares 2,719 displayed numbers across Tables I–III and S1–S22. It prints an external output directory containing `table_values.csv`, summaries and **Figs. 7 and 9** in PDF and PNG. Use `--output PATH` for a new directory outside this checkout.

Where paired scene records exist, the scripts replay the original fixed-seed calculations. Some rows have only published summaries. For these, the checks cover the supplied values and their presentation. See the [table and figure guide](docs/REPRODUCE_TABLES.md) and [numerical supplement](results/README.md) for scope, eligibility rules and uncertainty.

## Tier 2 · Full online evaluation

See [setup and model access](docs/SETUP.md) first. [Data downloads and index adaptation](docs/SETUP.md#download-links-and-index-adaptation) explains how to use [the preparation script](scripts/prepare_occ3d.py) without changing the original data. The first command below lists the frozen design without running a model. The second uses external paths configured as described in the guide.

```bash
python experiments/run_main_eval.py --split confirmation --plan
python experiments/run_main_eval.py --split development --method HYB2 --output ../pal-dev
```

The other entry points in [experiments](experiments/) cover fixed-history edits, motion placement, anchor bypass, observed-prefix ego poses and robustness. Online adapters call external DOME, COME and FlashOCC checkouts. The packaged online evaluation has not been rerun end to end on the benchmark. Archived results remain the numerical reference.

## Appendix A · Identifiers

| Paper | CSV or implementation |
|---|---|
| Direct / Re-denoise | `C1` / `C3` (strength 0.3, also `C3_s0.3` for COME) |
| Hold / Hold+CV | `NG_hold` / `NG_hold_cv` |
| Direct+CV / Re-denoise+CV | `C1_post` / `M1_post` |
| PALIMPSEST | `HYB2` (A0), `PAL_post` in placement |
| PALIMPSEST-M | `PAL_raw` |
| Hold+Anchor+CV | `HYB2_anchor_bypass` (A1) |
| Hold-first | `HYB` / `PAL_no_add` (separate runs of the same rule) |
| Rule clear / Hold+CV+Clear | `PAL_rule_clear` / `HoldCV_clear` |
| Age-reset hold, without / with CV | `LogOdds_age` / `LogOdds_age_cv` (add `_raw` before `_cv` for explicit memory) |
| Erasure / learned fusion | `HYB2_erase` / `C2` (historical fusion diagnostics only) |
| Released / pinned | `PAL_pre_free` / `PAL_pre_pinned` |

## Scope

- The controlled masks use offline ground truth for target placement. They can disclose object locations. Camera comparisons apply the same additional validity mask to both sources.
- Default policy O uses recorded future ego poses. Policy C extrapolates from the observed prefix and aligns the arriving prior. Future poses are used for offline scoring under C.
- The world models are frozen. Current corrections do not guarantee better forecasts or driving decisions. The recorded confirmation median of about 1.02 s per update with forecasting exceeds the 0.5 s frame interval.
- Obtain data and weights separately under the applicable [third-party terms](THIRD_PARTY_NOTICES.md). The repository excludes sensor imagery, ground-truth renderings and checkpoints.

## Citation

The author list is provisional.

```bibtex
@unpublished{palimpsest_occ,
  title  = {{PALIMPSEST}: Preserving Motion Corrections in Diffusion-Based Occupancy World Models for Autonomous Driving},
  author = {{Author List Pending Final Camera-Ready}},
  note   = {Manuscript},
  url    = {https://github.com/DriveMemory/PALIMPSEST-Occ}
}
```

## License

The original code, documentation and numerical supplement in this version are available under the [MIT Non-Commercial License (MIT-NC)](LICENSE). Commercial use requires prior written permission from the applicable copyright holders. Copies and substantial portions must retain the copyright notice and the full license.

MIT-NC is a project-specific license. See the [third-party notices](THIRD_PARTY_NOTICES.md) for the separate terms that apply to external software, data and model weights.
