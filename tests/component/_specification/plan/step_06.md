# Step 06: Component path syntax parser

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement `harness/component_paths.py`: `PathElement`, `ComponentPath` and
   `parse_component_path()`, which check the syntax of a component path during collection.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined. Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/component_paths.py` (mandated:
      [component_paths.md](../component_paths.md), section 1.4.1).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_component_paths.py` (suggested).
4. **Authoritative references.**
   1. Requirements: CP20 ([requirements_CP.md](../requirements_CP.md)), CP30, CP50, CP60, CP140, HL100 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 1.4 and 2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.1;
      `pytest_integration.md`: 11).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `ComponentPath` is a frozen dataclass with the fields `text` (the path as the user wrote it) and `elements`
      (a tuple of `PathElement`). `PathElement` is a frozen dataclass with the fields `name: str`,
      `indexes: tuple[str, ...]` (the texts in brackets, as written) and `call_number: int | None`. Its property
      `text` gives the name and the indexes as written, without the call number
      ([component_paths.md](../component_paths.md), sections 2.2.2 and 2.2.3).
   2. `parse_component_path(text: str) -> ComponentPath` reads the text from left to right: a name is the longest
      run of characters other than `.`, `[`, `]` and `:`; a text in brackets ends at the first `]`; a call number
      is the longest run of characters after `:` up to the next `.` or the end of the text. Then it checks each
      part ([component_paths.md](../component_paths.md), section 2.2.1).
   3. The rules of the parts ([component_paths.md](../component_paths.md), section 2.1):
      1. a name: `str.isidentifier()` is true, and `unicodedata.is_normalized("NFKC", name)` is true (CP30);
      2. a text in brackets: not empty, and each character is `-` or a character `c` for which
         `("_" + c).isidentifier()` is true; it has no NFKC rule (CP30);
      3. a call number: one or more ASCII digits; leading zeros are permitted; other digits are an error,
         although `int()` accepts them (CP50, CP60);
      4. no leading dot, no trailing dot, no empty element and no whitespace (CP30).
   4. The call number 0 is permitted on an element that is not the last element, and it is an error on the last
      element (CP60; [component_paths.md](../component_paths.md), section 2.3.1.3).
   5. An error raises `ValueError`. The message gives the requirement ID of the rule, the path, and the position that [component_paths.md](../component_paths.md), section 2.3.2, defines. For a name that is not in NFKC form, the message also gives the NFKC form.
   6. The parser does not change the text ([component_paths.md](../component_paths.md), section 2.2.4; CP20).
   7. The module imports no torch ([component_paths.md](../component_paths.md), section 1.4.1) and no xfuser
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11). It does not read or write rank logs
      or data files, and it does not use pytest ([component_paths.md](../component_paths.md), section 1.4; HL100).
   8. This step does not implement the error of the decorator that names the module and the class
      ([component_paths.md](../component_paths.md), section 2.3.3; Step 64), and it does not implement the path
      checks that need the model (Steps 10 and 11).
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. Valid paths: one element, several elements, several indexes on one element, the bracket texts `[0]`,
      `[-1]`, `[2-1]` and `[q]`, a name with a character that is not ASCII and is in NFKC form (`é`), a call
      number with leading zeros (`:03`), and `:0` on an element that is not the last element
      (`pipe.vae:0.decode`). `PathElement.text` and `ComponentPath.text` keep the written form.
   2. Each error of [component_paths.md](../component_paths.md), sections 2.1 and 2.3.1: the empty path, a
      leading dot, a trailing dot, an empty element, whitespace, a name that is not an identifier, a name that is
      not in NFKC form (the message gives the NFKC form), an empty bracket text, a bracket that is not closed, a
      wrong character in a bracket text, a digit that is not ASCII in a call number (`٣`), a negative call number,
      and `:0` on the last element. Each message gives the requirement ID and the position
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.1).
   3. In a fresh interpreter: `import harness.component_paths` loads no `torch`, no `xfuser` and no `pytest`
      module.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_component_paths.py` ([harness_tests.md](../harness_tests.md), section 3.3).
   2. Checklist:
      1. the dataclasses and the parser agree with [component_paths.md](../component_paths.md), section 2;
      2. each error message has the requirement ID, the path and the position;
      3. no import of torch, xfuser or pytest.
