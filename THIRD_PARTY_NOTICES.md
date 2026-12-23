# Third-party notices

The [MIT Non-Commercial License (MIT-NC)](LICENSE) covers the original code, documentation and numerical supplement in this version. Each external project retains its own copyright and terms. No external repository, pretrained weights, sensor recordings, occupancy annotations or rendered dataset views are included.

| Dependency | Revision or dataset | Terms and access |
|---|---|---|
| [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D#license) | Occ3D-nuScenes, 200 × 200 × 16 | The maintainers specify [MIT](https://github.com/Tsinghua-MARS-Lab/Occ3D/blob/master/LICENSE) for their generation code and generated data and require agreement to the source dataset terms. |
| [nuScenes](https://www.nuscenes.org/) | v1.0 trainval | Register with the provider. Review the [terms of use](https://www.nuscenes.org/terms-of-use) and [data access conditions](https://www.nuscenes.org/data-format), including the noncommercial restrictions on the research distribution. Contact the provider for commercial licensing. |
| [DOME](https://github.com/gusongen/DOME) | `02677f93cf5056daaceb8ccf52d328bdf3635183` | [Apache-2.0 source](https://github.com/gusongen/DOME/blob/02677f93cf5056daaceb8ccf52d328bdf3635183/LICENSE) |
| [COME](https://github.com/synsin0/COME) | `d88378b43e37ef17c108ff0213646db568d0879b` | [Apache-2.0 source](https://github.com/synsin0/COME/blob/d88378b43e37ef17c108ff0213646db568d0879b/LICENSE) |
| [FlashOCC](https://github.com/Yzichen/FlashOCC) | `449dc7947d6549ccb72a99d6f6d8c02f166ec0dd` | [Apache-2.0 source](https://github.com/Yzichen/FlashOCC/blob/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd/LICENSE) |
| [MMDetection](https://github.com/open-mmlab/mmdetection/tree/v2.25.1) | v2.25.1 source for the camera adapter | [Apache-2.0 source](https://github.com/open-mmlab/mmdetection/blob/v2.25.1/LICENSE) |

Source code licenses alone do not establish redistribution rights for training data, pretrained weights or dataset-derived illustrations. Consult each provider before downloading, reusing or redistributing these materials. Keep local model and data directories outside the repository. Cite the corresponding upstream works when using their data or models.

The adapters invoke code from user-supplied checkouts at runtime. The camera adapter builds the upstream BEVPoolv2 extension and loads selected upstream definitions in memory. It omits registry decorators. No upstream files are edited. The software is provided without warranty. The research evaluation does not establish suitability for vehicle control.
