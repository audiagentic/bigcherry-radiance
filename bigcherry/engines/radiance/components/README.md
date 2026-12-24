# Radiance components

Run `PYTHONPATH=tools python -m bigcherry feature-report --inventory` from the checkout.
The report joins declared targets, setting status and patch selection to common
feature IDs. See the [offline guide](../../../docs/guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
and the [generated catalogue](../../../docs/reference/engines/radiance/ENHANCEMENTS.md).

Follow [engine.toml](../engine.toml) for component membership and injected
build inputs. The [serving owner](serving/README.md) resolves native settings
and [the serving contract](serving/contract/README.md) describes the wire.
[Remote MoE](moe-remote/README.md) owns worker execution. Check the
[kernel catalogue](../../../docs/reference/engines/radiance/KERNEL_CATALOG.md)
for row-level evidence. The reported component target list alone does not
prove a model's shape is implemented.

When adding a capability, document it in its owner, associate it with the
[shared catalogue](../../../tools/bigcherry/analysis/radiance_catalog.py)
and add a small positive and negative example. Prefer existing upstream
options and implementations wherever they meet the same requirements.
