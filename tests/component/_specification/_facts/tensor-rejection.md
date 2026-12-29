# Access to tensor properties during rejection

## Facts

1. On CPU a tensor subclass whose `__torch_function__` returns `NotImplemented` for all operations raised `TypeError` on `t.layout`. The error identified `torch.Tensor.layout.__get__`.
2. In the same probe `is_supported_tensor(t)` returned `False`. Both `input_tensors()` and `compare_outputs()` raised the same error. The comparison produced no list of differences even with a second, ordinary mismatch.

## Consequences

1. A type check can protect the byte view and still leave the rejection message unsafe. A type name suffices to explain rejection by exact type.
2. In replay an exception from the comparison ends the rank under [the defect rule](../instance_a_7_3.md#L40-L45). [The comparison contract](../instance_a_7_7.md#L24-L28) expects a difference for the affected output.

## How the facts were established

[CPU probe](tensor-rejection_code.md) on 2026-12-29 with CPython 3.12.3 and torch `2.13.0+git3369fa2` at xDiT `02a62fc7ab9174f61c4740cad16f64128e702485`. The [type check](../../harness/data_files.py#L88-L97) short-circuits. The [input check](../../harness/data_files.py#L330-L336) and [output comparison](../../harness/data_files.py#L278-L283) both call [the formatter](../../harness/data_files.py#L542-L544), which reads the layout unconditionally. The probe used one synthetic subclass. It establishes no failure for the [other subclasses tested separately](tensor-subclass-compare.md).
