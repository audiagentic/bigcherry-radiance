# Serving manifest contract registry

`serving.toml` is the one authoritative description of the serving manifest wire contract (`bigcherry/v3`, the only
edition; specification: `docs/design/serving-manifest-v2/spec.md`). The build generates everything else from it with
`generate.cpp` (`bc_contract_gen`), into the build directory: the typed model and codec the owner and the engine link, the
JSON Schema and the field reference. What is committed is the contract's identity and its two reference copies:

| Committed file | What |
|---|---|
| `docs/design/serving-manifest-v2/serving-manifest.v3.schema.json` | The JSON Schema 2020-12 (identical bytes to the generated `serving-v3.schema.json`). |
| `docs/design/serving-manifest-v2/serving-fields.md` | The field reference (identical to the generated `serving-fields.md`). |

Generated, not committed: `serving_types.h` (the typed model, `bc::serving::v2` namespace, one struct per object, enum classes
with wire-name tables, `kFields`), `serving_codec.h` and `serving_codec.cpp` (one strict decoder per struct and `apply()` for
each patch def).

There is no whole-schema hash. A change matters only to what reads the changed field: the strict reader, the generated
codec and `kFields` are built from this registry, release tooling compares the edition and the shipped binaries, and the
closed-contract rules (spec §8: what needs a new edition) are held by review and the reader's conformance tests. A new
optional field leaves every stored manifest readable.

A defaulted option added later also stales nothing: a member equal to its default counts as absent in the stored-plan key
and its recorded inputs, in the plan-cache key (the resolver's `schema_defaults()`), and in the replay's execution
projection (the registry `default`). So give a new setting a default that means what its absence meant, and never change
what an existing default means without expecting stored plans to be sealed again.

## Regenerate

After a change to `serving.toml`, rewrite the two committed copies (seconds, no engine build):

```
python3 engines/radiance/components/serving/contract/refresh.py
```

CI runs `bc_contract_check` (a card-free component test): it regenerates in memory and fails, naming the file and the
first differing line, when a committed copy differs, and it verifies every default against its source.
(`tools/tests/core/test_serving_manifest_v1_contract.py`) checks the two schema copies are byte-identical and validates
the examples against them.

## Format

All numbers are integers. A float anywhere in the registry, a `number` kind, or a float inside a `constraints` fragment is
refused. Every table's keys are closed: an unknown key is refused, naming it.

- `[contract]`: `api_version`, `kind`, `contract_version` (must match the `api_version` suffix), `schema_dialect`,
  `schema_id`, `title`, `namespace` (of the typed model), `lifecycle` (every value's provenance lifecycle).
- `[[class_default]]`: `path`, `class` (`envelope`, `policy`, `fact`, `derived`, `tuned`, `diagnostic`). The longest
  matching path prefix gives a field its provenance class; a path has one rule. Every value in the document must be
  covered. `envelope` is a registry classification, not a provenance record class: it marks the integrity fields
  (`apiVersion`, `kind`, `metadata`, `provenance`), which identify the document rather than configure it. It decides
  nothing about provenance coverage, which follows spec §7 (only `metadata.content_digest` and the provenance records
  themselves are exempt); how a record for an identity field such as `metadata.producer.build_sha256` is classed is
  settled with the coverage check (RSC08 slice 2 follow-up). The other classes are exactly the record's `class` values.
- `[[calibration_key]]`: `key`, `doc`, and the value's type as `value_kind` (`ref`, `integer`, `string`, `enum`,
  `boolean`) with `value_ref`, `value_minimum`, `value_maximum`, `value_exclusive_maximum`, `value_min_length`,
  `value_pattern`, `value_values`. The schema's calibration `key` enum and its per-key value rules come from this table.
- `[[def]]`: a shared type under `$defs`: `name`, `doc`, and `kind` = `integer` or `string` (with scalar constraints),
  `object` (with `cpp`; its members are `[[field]]`s under `$defs/<name>/`), or `patch` (`of` = an object def, `cpp`):
  every member of `of`, recursively, made optional, each object a nonempty partial map (spec §2.2). A patch def has no
  fields of its own.
- `[[field]]`: one schema node, parents before children, members in document order. `path` is a JSON Pointer from the
  document root (`""` is the root), or `$defs/<name>/...` inside an object def; `[]` is an array's item and `*` a map's
  value. Keys:
  - `kind`: `object` (needs `cpp`, a C++ type name; optional `min_properties`, `constraints`), `map` (`key_ref`,
    `required_keys`, `min_properties`; its value is the `[[field]]` `<path>/*`), `array` (`item_kind`: `object`, whose
    item is the `[[field]]` `<path>/[]`, `tuple` with `tuple` = element defs, or a scalar kind with `item_ref`,
    `item_min_length`, `item_minimum`, `item_values`, `item_pattern`; `min_items`, `max_items`, `unique_items`),
    `integer` (`minimum`, `maximum`, `exclusive_maximum`, `const`), `string` (`min_length`, `max_length`, `pattern`,
    `format`, `const`; a `pattern` requires a `max_length`, spec §11 amendment 7), `boolean`, `enum` (string `values`, `cpp_type`), `int_enum` (integer `values`), `ref` (`ref` = a def),
    `calibration_key` and `calibration_value` (the two members of `/spec/calibration/[]`).
  - `doc` (required, nonempty); `optional` (not in the parent's `required`); `nullable` (also accepts `null`; not for
    containers); `cpp_member` (when the JSON name is not a C++ identifier, e.g. `class`); `radiance_option` and
    `radiance_config` (the engine flag and native `Config` destination the field binds to, spec §3).
  - `default` and `default_source` (together or neither; scalar fields, or a ref to a scalar def): the schema default
    (spec §7, §11 amendment 9) and where it comes from, `radiance:Config.<member>` (must equal the field's own
    `radiance_config`) or `setting:R3_<NAME>`. `bc_contract_gen RADIANCE_SRC COMPONENT_TOML...` and `bc_contract_check`
    compare the value with the `Config` initialiser in `core/rad_core.h` or the setting's `default` and fail on any
    difference; an initialiser that is not a simple literal is no source, so such a field has no default.
  - `error_class`: the decoder's code for every fault in this subtree (`provenance_invalid`, `calibration_invalid`,
    `ownership_mismatch`, `plan_mismatch`, `invalid_value`, `unsupported_version`); `mismatch`: a const field's code when
    the value differs (default `invalid_value`).
  - `constraints`: an object's extra rules the typed model does not express (cross-field `if`/`then`), as a JSON array
    in a TOML literal string, emitted verbatim as the object's `allOf`.

C++ names are checked before anything is generated: struct and enum names are unique (`CalibrationKey`,
`CalibrationValue` and `FieldInfo` are reserved); two enum fields share a `cpp_type` only with identical values; every
enumerator (from an enum value or a calibration key) is a C++ identifier and unique within its enum, which has at most
256 values; members are unique within their struct; the namespace is identifiers joined by `::`. Referenced defs fit
their use: a map's `key_ref` is a string def, tuple elements are integer defs, a calibration value refers to an integer
or string def. Counts are not negative. A tuple item takes no scalar `item_*` attribute.

## Serving manifest v3

The registry is the v3 edition only: the v2 base and the `[successor]` layering were flattened into it. The C++ namespace keeps the name `bc::serving::v2`.

Field declarations can restrict provenance through `origins` and `confidences`. Omitted attributes leave the respective value unrestricted. See the [manifest specification](../../../../../docs/design/serving-manifest-v2/spec.md) for resource admission and calibration.

## Owner policy defaults

`[[owner_setting]]` declares `name` (a unique C++ identifier), string `default`, and `doc`.
These settings govern resolution before a manifest is published; they are not additional wire
fields. The generator emits named
`kOwnerDefault_<name>` constants and an owner-settings section in `serving-fields.md`.
The resolver parses each default through the same validator as authored settings.
`host_kv_auto` is the owner-requested `1.5x kv`; `host_system_reserve` is the proposed
fraction `0.2` of MemTotal. Decimal fractions stay strings in this integer-only registry.
