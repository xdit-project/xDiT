# Class swap dispatch through a metaclass or a callable that reports another class

## Facts

1. A metaclass redirected reads of `Target.__call__`. Before interception, `x(1)` returned 2. After the class swap, it returned 10 with counting off, during capture and through the replay target.
2. A callable without a binding descriptor reported `types.FunctionType` as its `__class__`. As the declaration of `ProxyTarget.__call__` it received one argument before the swap and two afterwards in each of the three modes.
3. Both paths resolved without errors. Each observer received arguments `(1,)` and the changed result.

## Consequences

1. The function override (`12723f47:tests/component/harness/call_tracking.py#L307-L318`) can use a different function from ordinary invocation, or pass the receiver to a non-function. The distinction between functions and other declarations in [class-swap-call-descriptors.md](class-swap-call-descriptors.md) requires the actual declaration and its exact type.
2. A comparison of capture with replay cannot detect either change in these examples. A control call before installation distinguishes both cases.

## Evidence

The [CPU probe](swap-call-lookup_code.md) ran on CPython 3.12.3 at xDiT commit `12723f47ab8a86646e434da10334890e22cbb939`. The cases use synthetic classes and no model. Neither changes the declaration after installation.
