# Performance-transfer contracts

`contracts.py` defines the versioned interchange boundary for the 950PR to
950DT prediction pipeline. It validates data; it does not parse HiVM, load
hardware defaults, schedule work, or fit a model.

Version 1 readers accept `1.x` and reject unknown major versions. Compatible
extra fields belong in `extensions`; incompatible meanings require a new major
version. Durations use microseconds, traffic and capacity use bytes, bandwidth
uses bytes per microsecond, frequency uses hertz, and cycles remain cycles. A
null unknown needs an `unknown_reasons` entry; numeric zero remains a real value.

Hashes use canonical UTF-8 JSON with sorted string keys and finite numbers.
`WorkloadCase.identity_hash()` excludes the artifact path but includes its
content hash, arguments, and launch. `DeviceProfile.hash_content()` includes
dependency hashes, so callers must hash referenced table bytes.

`KernelWorkload.ir` is a runtime reference to the existing `KernelIR`.
Serialization stores `ir_ref` and `semantic_hash`. A reader that needs the IR
passes an `ir_resolver` to `KernelWorkload.from_dict`; this contract does not
introduce a second compiler IR codec.

```python
from core.perf_transfer import Evidence, SCHEMA_VERSION

item = Evidence(
    schema_version=SCHEMA_VERSION,
    kind="user_provided_spec",
    source_ref="task input: 950DT HBM specification",
    source_hash=None,
    device_id="950DT",
    collected_at=None,
    scope="device HBM aggregate; decimal TB/s",
    uncertainty=None,
    transfer_policy="target_only",
    unknown_reasons={
        "source_hash": "no standalone source file",
        "collected_at": "not provided",
        "uncertainty": "not provided",
    },
)
assert Evidence.from_dict(item.to_dict()).to_dict() == item.to_dict()
```

Invalid examples are covered by tests: unknown major versions, NaN/Infinity,
missing null reasons, malformed hashes, incomplete target artifacts, overlapping
calibration selectors, failed predictions containing latency, and completion
without a human review record.

Use `adapt_operator_result(result, split_verified=False)` by default. It keeps
total latency while returning unknown body and overhead with a reason. Set
`split_verified=True` only when the producer guarantees the two components were
separately populated and sum to total; historical zero defaults are not proof.

Software review is separate from target validation. `IssueReview` requires a
human record bound to a commit/artifact hash before `reviewed_complete`, while a
software-reviewed `PredictionRecord` may still be target `unvalidated`.
