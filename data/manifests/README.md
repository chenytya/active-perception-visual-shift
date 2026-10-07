# Object-instance manifests

The JSON templates contain empty instance lists. Populate them with one entry per 3D object instance:

```json
{"instance_id": "class_a_instance_01", "class_name": "class_a", "asset_path": "path/to/object.usd"}
```

`train_instances.json`, `val_instances.json`, and `test_instances.json` describe disjoint instance partitions. All renders of an instance belong to its partition. Test instances represent unseen instances of the closed-set classes. Asset paths point to separately managed assets; the templates contain no dataset binaries.
