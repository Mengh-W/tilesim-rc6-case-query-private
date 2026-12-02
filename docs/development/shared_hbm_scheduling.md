# Full-core timing and shared HBM

`bandwidth.shared_hbm.scope` supports `all_groups`. Each explicitly
mapped AIC/AIV task has independent resource clocks,
and each request moves its own bytes once (`replicas=1`). End-to-end latency is
the latest event completion. Cross-group dependencies stay in the timing graph.

The scheduler accepts a chip-wide HBM capacity and optional per-group read,
AIC-write and AIV-write capacities. Capacities are decimal GB/s. Each `cv_group`
first applies its local capacity to native demand; the chip-wide capacity then
scales aggregate HBM demand proportionally. Allocation is recomputed when
requests arrive or complete. Startup and dependency waits consume no bandwidth.
The 950PR_9579 bandwidth configuration enables this scheduler.

Read misses and the HBM portion of each GM write consume chip-wide capacity.
The L2 write portion uses its own pool. Both portions must finish before a
dependent event starts. The [950PR bandwidth model](shared_hbm.md) describes
the configured fractions, port limits and allocation across AIC and AIV lanes.

All-core L2 evaluation uses the existing online SDCM provider. Physical accesses
update cache state at actual issue time, so scheduling can change interleaving
and hit rates. Cache capacity and associativity come from the evaluation
configuration. The 950PR_9579 configuration sets the L2 capacity to 128 MiB.

Component work is accumulated from each event's `unit_latency`. COPY service
includes throttling; trace request lifetime also includes startup and waits.
Report aggregation is separate from this per-core accounting.

## Input requirements

GM traffic must come from an explicit COPY, DATA_COPY, DATA_COPY_PAD, FIXPIPE
or LOAD_DATA event with physical `transfer_instructions` from its cost model.
Operator DSLs and frontend adaptors must express a GM-to-GM move as a read
into local memory followed by a write to GM. The scheduler rejects a direct
GM-to-GM descriptor or composite GM traffic it cannot charge to a transfer.
The SDCM fallback controls L2 history. Disabling that history still leaves HBM
traffic to account for, so these inputs raise an error in either L2 mode.

## Tests

Tests use constant native paths and explicit capacities, bytes, launch groups,
arrival times and dependencies. They verify conservation, independent pools,
full-core timing, trace-on/off equivalence and compatibility with unbounded
scheduling. Run `python -m pytest tests/ut/core/backend/evaluation -q`.
