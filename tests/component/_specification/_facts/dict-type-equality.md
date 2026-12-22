# Descriptor type equality and undo of an attribute test

## Facts

1. A pure Python descriptor called `__dict__` returned an empty dictionary. Its metaclass compared the descriptor class equal to every type. The tuple membership check in `12723f47:tests/component/harness/call_tracking.py#L108-L118` accepted the descriptor, whose name was also `__dict__`.
2. The test of `holder.fn` wrote to the owner of the bound method. The dictionary check and the read through the path both failed. The resolver reported CP15. Before resolution, `o.fn()` returned `"original"`. Afterwards it returned `"method"`.

## Consequences

1. The name check described in [dict-slot-alias-hides-writes.md](dict-slot-alias-hides-writes.md) covers slot aliases. A user-defined descriptor can pass both checks and hide the write from the undo (`12723f47:tests/component/harness/call_tracking.py#L525-L552`).
2. The test for an exact built-in descriptor type needs identity comparisons to avoid calling metaclass equality.

## Evidence

On CPython 3.12.3, the [CPU probe](dict-type-equality_code.md) used the resolver at xDiT commit `12723f47ab8a86646e434da10334890e22cbb939`. It used one synthetic owner. The result does not establish that any xDiT pipeline uses such a descriptor.
