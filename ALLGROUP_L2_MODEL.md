# Full-core timing and shared bandwidth

The current 950PR default is `shared_hbm.scope: all_groups`. Every explicitly
mapped AIC/AIV task is timed, with independent resource clocks and one copy of
each request's bytes. Cross-group dependencies stay in the event graph.
End-to-end latency is the latest event completion. The optional
`representative_group` mode retains the earlier replica approximation.

See [the shared-bandwidth model](docs/development/shared_hbm.md) for the current
resource limits, parallel HIT/MISS write paths, service-time definition, L2
update order, component statistics, and reproducible test commands. That page
is the maintained specification; old test fixtures may deliberately use other
limits to exercise configuration behavior.
