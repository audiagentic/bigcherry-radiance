# Helper kernel settings

The worker loads its ordered providers through the registry. It checks the ABI, layout,
open callbacks and card coverage before it uses a row. It has no per-plugin settings loop.

## W4 selection

The XTX launcher reads `bc_engine_settings_snapshot()` in `libr3d-bc/r3_moe_settings.h`.
Both executables link the engine callback. The worker never installs an engine manifest,
so the callback returns zero and the snapshot keeps its defaults. Native, FP16 and half
activation staging are all enabled. This selects form 3, the same choice every shipped
helper profile made before KSR05. A previous provider with no installed helper settings
also uses that default.

In the engine, the admitted manifest controls `moe_native`, `moe_fp16` and `moe_ahalf`.
The helper has no overrides for these switches. The private GEMV timing probe has been
retired. To keep measurements from older installations, see [records-migrate](../serving/README.md#converting-stored-manifests-records-migrate).

## Checks

- `r3_helper_plugin_config_test` links the worker's core and checks the callback and
  snapshot with no admission.
- `r3_helper_plugin_set_test` exercises registry ordering, card matching and cleanup.
- Built-library tests check that neither helper configuration symbol is exported.
  The XTX dispatch test compares all four engine forms and the worker default with
  recorded launches.
- The worker still sets `GPU_MAX_HW_QUEUES` before HIP startup from the lane count.
  HIP and the system loader retain their runtime environment contracts.
