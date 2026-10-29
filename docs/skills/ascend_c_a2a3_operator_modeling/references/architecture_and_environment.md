# Architecture And Environment For Ascend C A2/A3

## Architecture Naming

Always record three names before reading target-specific source:

| Field | Meaning | Examples |
|---|---|---|
| `product_name` | User/product name | A2, A3, A5, Ascend 910B1, Ascend 910B3, Ascend 950 |
| `source_arch_tag` | Tag used by Ascend C/CANN source | `arch22`, `v220`, `dav_c220`, `arch35` |
| `tilesim_arch` | TileSim enum/config | `ASCEND_910B1`, `ASCEND_910B3`, config folder under `core/config/arc_config/` |

Rules:

- This skill targets Ascend C A2/A3 / 910B-style kernels, usually `arch22`, `v220`, or `dav_c220` source paths.
- A5 / Ascend 950 is commonly associated with arch35/VF paths.
- A2/A3/910B-style kernels are not A5. Do not use arch35/VF implementation details to justify arch22/A2A3 models.
- Profiling architecture and TileSim backend profile must match. If `msprof op` is from 910B3, run TileSim with 910B3 unless there is a documented reason not to.
- CAModel architecture must be explicitly confirmed from the simulator command/config; do not infer it from the local machine name.

## Environment Sources

The skill supports several artifact sources. Choose the lightest source that can answer the task.

| Source | Use When | Required Evidence |
|---|---|---|
| local-only | Building DSL or local structure tests | TileSim trace, summary, test logs |
| existing artifact | User already collected msprof/CAModel | artifact root, commands/logs if present, raw csv/json/bin files |
| user SSH server | User provides server and env | SSH profile, source/env command, remote repo paths |
| CANN Lab | User asks to collect in CANN Lab | CANN version, simulator/backend, msprof command, output paths |
| local 910B server | User explicitly names this environment | connect instructions, env setup, remote paths |

Do not hard-code a private 910B3 host in the skill. When a known local server is useful, treat it as one selectable profile supplied by the user.

## msprof Modes

| Command | Meaning | Typical Outputs | Notes |
|---|---|---|---|
| `msprof op` | Hardware single-op profiling | pipeline csv, profiling db/csv, `visualize_data.bin` | May not include CAModel `trace.json` |
| `msprof op simulator` | CAModel/simulator single-op profiling | `trace.json`, `visualize_data.bin`, instruction/pipeline summaries | Use this for event-level simulator comparison |

`visualize_data.bin` can appear in both modes. Do not treat it alone as CAModel success. For CAModel event comparison, confirm `trace.json` or equivalent simulator event data exists.

## Artifact Directory Contract

For each case, keep all raw and derived data together:

```text
output/accuracy/<project>/<case_id>/
  case.json                         # shape/dtype/layout/tiling/core metadata
  source/                           # copied snippets or source commit metadata
  tilesim/
    machine_trace.json
    chrome_trace.json
    summary.json
    *.csv
  msprof_op/                        # hardware profiling if available
    raw/
    derived/
  camodel/                          # msprof op simulator if available
    trace.json
    visualize_data.bin
    raw/
    derived/
  compare/
    l0_l6_report.md
    tables/*.csv
```

Do not compare a full-grid TileSim trace against a single-block CAModel trace unless the task is explicitly single-block validation. Record blockDim, active core count, and logical tile count for both sides.
