# Architecture Parameters

TileSim bundles architecture profiles including:

| Architecture | Configuration | Performance model |
| --- | --- | --- |
| `910B1` | `arc_config/910B1/910B1.yaml` | Per-core-count transfer time curves + periodic-tail Cube |
| `910B3` | `arc_config/910B3/910B3.yaml` | Per-core-count transfer time curves + Cube + Vec split profiles |
| `910B4-1` | `arc_config/910B4-1/910B4-1.yaml` | Cube and Vector only |
| `950PR_9599` | `arc_config/950PR_9599/950PR_9599.yaml` | Cube and Vector only |
| `950PR_9579` | `arc_config/950PR_9579/950PR_9579.yaml` | Real-hardware bandwidth fits + uncalibrated Cube/Vec baseline |
| `950DT_9582` | `arc_config/950DT_9582/950DT_9582.yaml` | PR_9579 extrapolation: GM endpoint bandwidth ×2.5; CANN DT topology |

Load configurations through `core.arch.load_arch_config`. Architecture YAML
contains hardware topology and references performance profiles. A profile can
be one combined YAML file or split into `bandwidth`, `cube`, and `vector`
files. Performance functions are implemented under `core/arch/performance`;
TileOp code must not interpret fitted parameters directly.

For extension steps and required tests, see
[the microarchitecture configuration guide](../../docs/costmodel/microarchitecture_config_extension_guide.md).
