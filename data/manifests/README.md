# Object-instance manifests

The three JSON files now describe the frozen v2 dataset: 36 training, 12 validation, and 12 test instances, with six/two/two independent models per agreed class. The real source assets and rendered images are stored separately in `D:/robot_rl/YCB_Camera_Demo`; each manifest records `asset_root` and `dataset_directory`. This is the minimal entry schema:

```json
{"instance_id": "<stable unique model ID>", "class_name": "<one of the six class names>", "asset_path": "<real USD asset path>"}
```

The allowed `class_name` values, in class-index order, are `mug`, `bottle`, `can`, `bowl`, `camera`, and `laptop`; `configs/experiment.yaml` owns this list. For a `mug`, preserve a handle that may be hidden or visible across views; for a `bottle`, preserve mouth, neck, and body geometry; for a `can`, preserve an outline that may resemble a bottle or cup; for a `bowl`, preserve its top opening. A `camera` entry is a camera-shaped object with different features on different faces, not the movable RGB sensor. Capture `laptop` models at a fixed lid angle so the screen/keyboard and back/side views are comparable.

`train_instances.json`, `val_instances.json`, and `test_instances.json` describe disjoint instance partitions. Every class has ten independent source models with six training, two validation, and two test models. All renders of an instance belong to its partition. Rotations, color changes, and copies of a model remain the same instance. Test instances represent unseen models of the six known classes. Asset paths point to separately managed real assets; no dataset binaries are committed here. Source provenance, licenses, checksums, geometry screening, and visual acceptance records are retained. See [the v2 collection protocol](../../docs/collection_v2.md) for the fixed 7200-image scale and paired conditions.
