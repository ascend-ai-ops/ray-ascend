# Process capability evidence

Run `python -m ray_ascend.capabilities` from the checkout for a fresh-process
report. For an existing driver or actor, call the following in that process.

```python
from ray_ascend.capabilities import snapshot

report = snapshot()
```

The probe reads package metadata and already loaded Ray registries. It never
calls registration APIs or starts a cluster. A new CLI process will normally
report unknown registry state. A source checkout may have a development
version and no stamped commit. The caller should record the checkout revision.

| Field | Meaning |
| --- | --- |
| distributions | Installed package metadata, independent of runtime imports |
| exported | A callable plugin entry point exists |
| registry_key | The key exists, is absent from a readable registry, or is unknown |
| execution | Requires a separate authorized operation on the intended path |
| device_binding | Requires independent evidence from the scheduler and device |

Record the worker identity, site, timestamp, and expiry outside this report.
Do not reuse a driver's observations as evidence for an actor. Keep HCCL
collectives separate from HCCL and YR tensor transport. Registry keys do
not establish which implementation owns a name or which devices it supports.
A planner must obtain independent evidence before admitting work.

Run `python -m unittest tests.test_capabilities` for local contract checks.
