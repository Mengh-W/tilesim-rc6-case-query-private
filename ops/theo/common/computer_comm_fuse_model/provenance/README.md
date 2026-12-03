# Model provenance

`original_model_release/` is retained as an immutable source-release evidence
snapshot. Its internal filenames, identifiers and checksums are intentionally
preserved byte-for-byte so that the original source provenance remains
auditable. They are historical source labels only; the active TileSim package,
Python API, CLI, examples, tests and user-facing documentation use
`computer_comm_fuse_model` / `Computer-Comm-Fuse-Model`.

Do not edit files under `original_model_release/` in place. If the provenance
snapshot must be replaced, add a separately versioned evidence directory and
record its source archive hash.
