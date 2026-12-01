# Local Isaac Sim launchers

These are the actual Windows launchers used for the completed v2 collection.
Copy these files into `D:\robot_rl\YCB_Camera_Demo`, alongside the repository's
`scripts`, `simulation`, `policy`, and `configs` directories. Copy
`data/manifests/frozen_assets_v2.json` to that folder's
`assets/frozen_assets_v2.json`. Model binaries and converted USD dependencies
remain in the existing local assets directory; their recorded hashes are checked
before capture. The launchers expect Isaac Sim at `D:\IsaacSim\6.1.0`.

Run `RUN_COLLECTION_V2.bat` to verify and resume the existing collection. To use
a separate output directory, invoke `run_collection_v2.ps1 -OutputDirectory
"D:\robot_rl\YCB_Camera_Demo\outputs\my_collection" -Resume`.

See `docs/collection_v2.md` for the protocol and
`docs/collection_v2_delivery.txt` for the completed local run's results.
