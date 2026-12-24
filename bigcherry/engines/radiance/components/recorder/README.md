# Radiance recorder

Use [native diagnostics and paired receipts](../../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run)
for effective configuration. The [existing serving snapshot](../serving/feature_state.cpp)
describes admission. Check both before introducing new measurements.

For missing counters, implement the [provider interface](recorder.h)
beside the owning feature. Follow the [existing providers](providers.cpp)
for host KV and scheduler metrics. Keep names, units, versions and missing
values explicit. Test through the [CPU fixtures](tests/) and reuse the
[measurement record contract](../../../../docs/reference/tooling/TOOLING.md#recorder-snapshots-mrc09).
The [feature report](../../../../tools/bigcherry/cli/feature_report.py)
is a reader. It never starts a server or polls counters.
