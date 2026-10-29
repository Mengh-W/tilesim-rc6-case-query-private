# SDCM source oracle

`sdcm_reference.py` is copied from commit
`6f08e7e3c6d02d94e2493edc06f2406a00894b2d` (`dev_wzb/L2_SDCM`), file
`core/backend/engineering_costmodel/core/cache_hit_caculator.py`.
Only the legacy `Tile` annotation import is replaced with `Tile = object`,
plus the provenance comment. Do not import this fixture from runtime code.

The original 20 cases are preserved in `test_l2_sdcm_reference.py`. Its SDCM
adapter compares the new algorithm with this oracle before returning the new
result. Legacy Section canonicalization, FIFO and L1 tests exercise only the
isolated oracle; those backends are intentionally not restored.

`test_l2_sdcm.py` additionally compares 80 streams generated with seed 9031,
including grouped reads/writes and weighted statistics. The absolute tolerance
is `1e-12`, with relative tolerance disabled.
