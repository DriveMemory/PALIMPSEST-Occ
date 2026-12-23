# Setup

## CPU verification

Use a source checkout so that `scripts` and `results` are present together. The reference CPU run used Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, Matplotlib 3.9.2, PyYAML 6.0.1 and pytest 9.1.1. Installation may require a network connection. Verification itself is offline. Keep assertions enabled.

```bash
python -m pip install -r requirements.txt
python scripts/verify_all_results.py --output ../pal-check
python -m pytest tests/
```

Use an unused output path on each run. Without `--output` the script creates a new directory under the system temporary directory. The plots use Arial if available and DejaVu Sans otherwise. CSV bytes matter, including line endings and byte order marks.

## Online evaluation prerequisites

Use isolated Linux environments. The archived runs used Python 3.10, PyTorch 2.7.0 with CUDA 12.8, torchvision 0.22.0, NumPy 1.24.4, SciPy 1.15.3, MMEngine 0.10.7, pyquaternion 0.9.9, timm 1.0.27 and einops 0.8.2. These are reference versions from the original environments. The repackaged entry points have only undergone static and CPU checks.

1. Install a compatible CUDA build of PyTorch and torchvision. From the release root install `python -m pip install -e ".[online]"`. Follow the upstream installation notes for platform-specific dependencies. The archived environments also contained diffusers 0.24.0 and huggingface-hub 0.25.2.
2. For COME use a separate environment with xformers 0.0.30, mmcv-lite 2.1.0 and mmdet 3.3.0. DOME and COME use overlapping module names. Each invocation imports one model registry.
3. For FlashOCC use mmcv-lite 2.1.0, Pillow, OpenCV 4.11, Ninja and a matching CUDA toolkit and C++ compiler. Set `CUDA_HOME` for the installed toolkit. The original build targeted `TORCH_CUDA_ARCH_LIST=9.0+PTX`. Choose a supported target for your device. The adapter uses a separate MMDetection **source checkout** at v2.25.1 for ResNet and ResLayer. It does not install that version over the runtime registry.
4. Obtain only trusted upstream sources, pickles and checkpoints. Python configuration files, serialized objects and extension sources can execute code. Check revisions and hashes before use. The public repository has no automatic download step.

### External sources and paths

All locations are supplied via the corresponding environment variables or CLI arguments. Check out the revisions below in separate directories. See [third-party notices](../THIRD_PARTY_NOTICES.md) for terms.

| Variable / option | Required external content |
|---|---|
| `PAL_DOME` / `--dome` | [DOME](https://github.com/gusongen/DOME/tree/02677f93cf5056daaceb8ccf52d328bdf3635183) at `02677f93cf5056daaceb8ccf52d328bdf3635183`, including `config/train_dome.py` and `dataset/dataset.py`. Required even for COME to construct the same pose fields. |
| `PAL_COME` / `--come` | [COME](https://github.com/synsin0/COME/tree/d88378b43e37ef17c108ff0213646db568d0879b) at `d88378b43e37ef17c108ff0213646db568d0879b` for transfer only. |
| `PAL_FLASHOCC` / `--flashocc` | [FlashOCC](https://github.com/Yzichen/FlashOCC/tree/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd) at `449dc7947d6549ccb72a99d6f6d8c02f166ec0dd` for camera evaluation. |
| `PAL_MMDET` / `--mmdet` | [MMDetection v2.25.1](https://github.com/open-mmlab/mmdetection/tree/v2.25.1) checkout for camera evaluation. |
| `PAL_DATA` / `--data` | Data root described below. |
| `PAL_WEIGHTS` / `--weights` | External checkpoint root described below. |
| `PAL_OUTPUT` / `--output` | A new directory outside the checkout. |

### Data

Register for [nuScenes trainval](https://www.nuscenes.org/), obtain [Occ3D-nuScenes](https://github.com/Tsinghua-MARS-Lab/Occ3D#occ3d-nuscenes) and use the **temporal v3 scene indices** linked in [DOME's data instructions](https://github.com/gusongen/DOME). Preserve the temporal order of each scene's records. The camera study also needs the six camera images and calibration records. Organize `PAL_DATA` as follows.

```text
nuscenes_infos_val_temporal_v3_scene.pkl
nuscenes_infos_train_temporal_v3_scene.pkl
nuscenes/gts/<scene>/<sample-id>/labels.npz
nuscenes/samples/<camera>/<image>
```

The evaluator resolves each sample ID by exact match to a subdirectory of its scene. Pass `--frame-key FIELD` for a custom index with ambiguous IDs. Labels must provide `semantics` (0–17) and `mask_camera`. The axes are x, y, z, the origin is (−40, −40, −1) m and voxels are 0.4 m wide. Label 17 is free space.

The released scene index contains names only. To reconstruct it, sort the 700 train and 150 validation names. With the same Python `random.Random(2026)` instance shuffle train, then validation. Reserve the first 100 training names for calibration. The first 50 validation scenes are development, the other 100 confirmation. S1 uses a fresh `random.Random(2026)` to sample 100 names from the sorted 600 remaining training scenes. Those scenes were in DOME pretraining. Use seeds 0, 1 and 2. See `protocol/splits.py` for the per-scene, frame and phase seed.

### Download links and index adaptation

- [nuScenes registration and data](https://www.nuscenes.org/nuscenes#download)
- [Occ3D project and license](https://tsinghua-mars-lab.github.io/Occ3D/) and [Occ3D-nuScenes folder](https://drive.google.com/drive/folders/1wZ-8OI1IJkrXo6BudFSGmaKXBUYQ3ts_?usp=share_link)
- [DOME validation index](https://drive.google.com/file/d/1VzINYKgQAnw_xERZ4Foqz2nD-SQpMhV0/view) and [DOME training index](https://drive.google.com/file/d/19l2zzinSWd4rinwDAkN1naa_Xjh2ZWhT/view)

The adapter accepts the layout above or an extracted Occ3D directory with `trainval/gts` and `trainval/imgs`. It also accepts `trainval` itself as the data root. The original validation index SHA-256 is `d174b9563adcfc2b0450d164dce108b11742197208436f70781d4187251da566`. The training index SHA-256 is `119f1cebc6362d5f26a6974b36f1307eb34105ff899b1d49ee2bf0febb47c1f5`. Use only trusted pickles.

```bash
# Set PAL_DATA to the external data root described above.
python scripts/prepare_occ3d.py --data "$PAL_DATA" --partition val
python scripts/prepare_occ3d.py --data "$PAL_DATA" --partition val --cameras --output ../indices
python scripts/prepare_occ3d.py --data "$PAL_DATA" --partition train --output ../indices
python experiments/run_main_eval.py --index-dir ../indices --frame-key sample_id --output ../dev-indexed
```

Without `--output` the script checks paths and poses only. Add `--check-arrays` to validate grid shapes and label ranges. With `--output` it writes a separate index for the 150 validation scenes or the 100 S1 training scenes, preserves frame order and adds `sample_id`. The optional `--cameras` checks six views and rewrites image paths relative to the data root. Use `--index-dir` for original indices stored separately or `PAL_INDEX_DIR` to select adapted indices in the evaluation CLI. No data files are copied. Keep all generated indices outside the repository and follow dataset terms.

### Weights

Follow the [DOME checkpoint instructions](https://github.com/gusongen/DOME), [COME model distribution](https://huggingface.co/synsin0/come) and [FlashOCC model zoo](https://github.com/Yzichen/FlashOCC). The camera checkpoint is [FlashOCC R50, 256 × 704](https://drive.google.com/file/d/1k9BzXB2nRyvXhqf7GQx3XNSej6Oq6I-B/view). The following paths are relative to `PAL_WEIGHTS`. Digests identify the files used in the archived runs.

| Checkpoint | SHA-256 |
|---|---|
| `occvae_latest.pth` (all) | `0c201b6e2cbc757c4d9f430a397d66a23549d221cd6612b33df43474c5a731d3` |
| `dome_latest.pth` (DOME) | `33dee0be7017da868303d980bb50b8bc2a8546dfb2a2b9d986bd159072125036` |
| `work_dir/dome_controlnet_3s/best_miou_world_model.pth` | `a04fb37a6c141f9f3c8ff1445224889d87edf6aef019294aa62438d0c07d310a` |
| `work_dir/dome_controlnet_3s/best_miou_controlnet.pth` | `060cfeebd2c8f710ea5cd7dca9d17af59dc820a1144ed077590767bfabaea56f` |
| `work_dir/unet/unet_past2s_future3s.pth` | `1ad36687ea665b1287d0b7a7881f958d919ebf98f4d41ccbb0efee18936fd5b2` |
| `flashocc-r50-256x704.pth` | `99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b` |

### Invocation

The CLI loads the corresponding YAML in `configs`. Override it with `--config FILE`. Use `--plan` to list the design without model imports. Use `--scene scene-0963 --seed 0 --method HYB2` on the development main entry for a single trajectory. Each online command below requires the external paths above and a GPU.

```bash
python experiments/run_main_eval.py --split development --output ../dev
python experiments/run_main_eval.py --split confirmation --output ../confirm
python experiments/run_washout_diagnostic.py --output ../wash
python experiments/run_placement_ablation.py --output ../placement
python experiments/run_anchor_bypass.py --output ../bypass
python experiments/run_causal_pose.py --check-prefix --output ../causal
python experiments/run_robustness.py --study come --output ../come-eval
python experiments/run_robustness.py --study camera --output ../matched
python experiments/run_robustness.py --study noise --output ../noise
python experiments/run_robustness.py --study age --output ../age
python experiments/run_robustness.py --study selection --output ../selection
python experiments/run_robustness.py --study memory --output ../memory
python experiments/run_robustness.py --study s1 --output ../s1
```

Each invocation writes a plan and per-group, method, scene and seed JSON records. Records contain the two current readouts, forecast scores at 1/2/3 s, routing counts, timings and applicable pose or edit diagnostics. The camera adapter builds its kernel in the output directory. Runtime timings include the local adapter overhead and can differ from the archived benchmark. These records do not overwrite or automatically update `results`.

The revision uses ten steps, math attention for DOME, no classifier-free guidance and the VAE posterior mean. The forecast decoder receives four history slots and six future slots. COME receives an inverted current mask with all future slots invisible. Observation corruption also applies to the four bootstrap frames. Under C the prefix check replaces all subsequent poses with NaNs and random values and requires identical conditioning poses. This test addresses pose construction. It does not test every possible channel of information leakage.

Training and the early learned diagnostic probes in Table S1 are outside this online implementation. Their available numerical records are included in Tier 1.
