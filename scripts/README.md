# Scripts

`scripts/` only contains reproducible maintenance, validation, and calibration tools. Runtime data belongs in `output/` and is not committed.

| Directory | Purpose |
|---|---|
| `maintenance/` | Repository maintenance, such as generating TileOp coverage and syncing runtime sources to msopmodeling. |
| `validation/` | Repeatable engineering and theoretical-model checks. |
| `validation/a5/` | A5 operator validation that does not require CAModel collection. |
| `validation/theoretical/` | PyTorch-to-theoretical-model golden checks and reports. |
| `calibration/ascend_c_api/` | Ascend C API kernel benchmarks and TileSim comparison tools. |
| `calibration/a5_camodel/` | A5 CAModel artifact fitting and report generation. |

Use `tests/` for regression checks that can run in pytest. Do not add historical benchmark results, generated reports, Python caches, or machine-specific remote wrappers here.

`maintenance/sync_to_msopmodeling.py` copies only TileSim runtime sources
(`api/`, `core/`, `ops/`, `tilesim/`, and `third_party/wheels/`) into a target
`msopmodeling/src/tilesim/`. Run it with `--dry-run` before applying a sync.
