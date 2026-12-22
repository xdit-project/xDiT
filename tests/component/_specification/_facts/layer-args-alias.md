# Forced arguments and YAML aliases across settings fields

## Facts

1. For `- {name: n, model: m, args: &a {height: 1}, tags: *a}`, the merged tags contained only `height` with both tested overrides.
2. Without overrides, the tags in instance A also acquired `warmup_calls`, `num_iterations` and `use_torch_compile`. With `{"args": {}}`, the tags in A retained only `height`.

## Consequences

1. Copying the whole settings dictionary preserves shared values, as in [yaml-cyclic-alias-values.md](yaml-cyclic-alias-values.md): fact 5. Updating the shared mapping can affect unrelated fields.
2. The merge of an args override (`12723f47:tests/component/harness/settings.py#L133-L152`) creates a separate dictionary. The layer update (`12723f47:tests/component/harness/settings.py#L112-L116`) does not. The example affects the returned settings. No effect on model execution was measured.

## Evidence

The [CPU probe](layer-args-alias_code.md) used CPython 3.12.3, PyYAML 6.0.3 and xDiT commit `12723f47ab8a86646e434da10334890e22cbb939`, with one shared YAML mapping.
