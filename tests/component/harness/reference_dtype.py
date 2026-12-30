"""The reference dtype of B: its permitted names and the field `reference` of the rank input (instance_b_new.md: 3).

Everything that depends on the permitted names is here, so that the names and the schema of the field exist once. The
configuration decorator uses the module during collection, and the rank imports it before `process_setup()`, so it
imports no torch and no xfuser at module level.
"""

# The names are strings, because the code that checks them during collection has no torch (test_definition_4.md: 4.1).
REFERENCE_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")


def make_reference(dtype: str) -> dict[str, object]:
    """Return the field `RankInput.reference` of B for `dtype`, one of `REFERENCE_DTYPES`.

    The name is not checked here: the decorator checks the parameter of the user, and the rank checks the field.
    """
    return {"dtype": dtype}
