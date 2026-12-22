# Component paths

See [component_paths.md](component_paths.md)

## 2. Syntax and checks during collection

### 2.1 Grammar

A path is a sequence of elements, separated by `.`. Each element is a name, then zero or more texts in brackets,
then an optional call number ([requirements_CP.md](requirements_CP.md): CP30, CP50):

```text
path     = element { "." element }
element  = name { "[" text "]" } [ ":" number ]
number   = digit { digit }
digit    = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9"
```

1. **Name** (CP30). A `str` for which `str.isidentifier()` is true and that is in NFKC form
   (`unicodedata.is_normalized("NFKC", name)`). Examples: `pipe`, `transformer_2`, `_legacy_pipe`, `é`.
   1. Reason for the NFKC form: Python converts each identifier in source code to the NFKC form, and `getattr` does
      not convert its argument. A name in another form, for example `ﬁlter` with the ligature `ﬁ`, thus cannot
      reach an attribute that source code defines (CP30).
2. **Text in brackets** (CP30). It is not empty, and each of its characters is `-` or a character `c` for which
   `("_" + c).isidentifier()` is true. Examples: `[0]`, `[-1]`, `[2-1]`, `[q]`. The text has no NFKC rule, because
   the keys of an `nn.ModuleDict` are strings, which Python does not convert. [component_paths_4.md](component_paths_4.md): 4.2.2 tells how the rank
   uses the text.
3. **Call number** (CP50, CP60). One or more ASCII digits. Leading zeros are permitted: `:03` selects the same calls
   as `:3`. Other digits, for example `٣`, are an error, although `int()` accepts them.
4. The grammar permits no leading dot, no trailing dot, no empty element and no whitespace (CP30).

### 2.2 Parser

1. `parse_component_path(text: str) -> ComponentPath` reads the text from left to right:
   1. A name is the longest run of characters other than `.`, `[`, `]` and `:`.
   2. A text in brackets ends at the first `]`.
   3. A call number is the longest run of characters after `:` up to the next `.` or the end of the text.

   Then the parser checks each part with the rules of item: 2.1.
2. `ComponentPath` is a frozen dataclass with these fields:
   1. `text`: the path as the user wrote it;
   2. `elements`: a tuple of `PathElement`.
3. `PathElement` is a frozen dataclass with these fields:
   1. `name: str`;
   2. `indexes: tuple[str, ...]`: the texts in brackets, as written;
   3. `call_number: int | None`.

   Its property `text` gives the name and the indexes as written, without the call number, for example `blocks[0]`.
4. The parser does not change the text. The case identifier is the path as the user wrote it (CP20). The call
   identifiers keep the names and the indexes as written ([component_paths_6.md](component_paths_6.md): 6.3).

### 2.3 Errors during collection

1. The decorator calls `parse_component_path()` for each key of `components`
   ([test_definition_1.md](test_definition_1.md): 1.9.1.6). These are errors during collection (CP140):
   1. a path that does not follow the grammar or the rules of item: 2.1 (CP30, CP50);
   2. a call number that is not a sequence of ASCII digits (CP60);
   3. the call number 0 on the last element (CP60). The counter of the last element is at least 1 when the rank
      checks the selection (CP80.2, component_paths_6.md: 6.1), so such a path never selects a call.
2. The parser raises `ValueError`. The message has the form `<ID>: <text> <path> at position <n>: <reason>`, so that a test can read its values without doubt. `<ID>` is the requirement ID of the rule, `<path>` is the `repr()` of the path, `<n>` is a position in decimal digits without leading zeros, counted from 0. The words of `<text>` and `<reason>` are free, but `<text>` holds no quotes, and `<reason>` is not empty. The position is:
   1. the position of the first wrong character;
   2. for a rule on a whole part, the position where the part starts: an empty path, a name that is not in NFKC form, an empty name, an empty text in brackets, an empty call number, and the call number 0 on the last element. NFKC can merge characters, for example `e` and U+0301 into `é`, so a name that is not in NFKC form has no single wrong character;
   3. for a `[` without a `]`, the position of the `[`.

   For a name that is not in NFKC form, `<reason>` also gives the `repr()` of the NFKC form, for example `'filter'` for `ﬁlter`.
3. The decorator raises its own error with the module and the class, chained with `raise ... from`
   (test_definition_1.md: 1.9.3).
4. All other path errors need the model. The ranks find them (component_paths_4.md: 4).
