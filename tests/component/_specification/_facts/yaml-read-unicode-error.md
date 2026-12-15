# YAML read of a text-mode file: `UnicodeDecodeError`, which cannot be rebuilt from a message

## Facts

In Python `3.12.3` with PyYAML `6.0.3` and the locale encoding UTF-8 (code in
[yaml-read-unicode-error_code.md](yaml-read-unicode-error_code.md)):

1. `yaml.safe_load(f)` of a file `f` opened with `open(path)` (text mode, as
   [run.py:618](../../../../../.ci/run.py#L618-L618) does) raises `UnicodeDecodeError` when the file has a byte that
   the encoding cannot decode, for example the Latin-1 byte `0xE9`. The exception is a `ValueError`, and it is neither
   an `OSError` nor a `yaml.YAMLError`: the text stream decodes the bytes before PyYAML gets them.
2. The same file opened with `open(path, "rb")` makes `yaml.safe_load()` raise `yaml.reader.ReaderError`, which is a
   `yaml.YAMLError`.
3. `type(e)("message")` for a `UnicodeDecodeError` `e` raises `TypeError` ("function takes exactly 5 arguments (1
   given)"). `raise ValueError(...) from e` works.

## Consequences

1. A rule that sorts the exceptions of a YAML read into `OSError` and `yaml.YAMLError` misses `UnicodeDecodeError` of a
   text-mode read.
2. Code that wraps an exception in "a new exception of the same class" fails for classes whose constructor needs more
   than a message, for example `UnicodeDecodeError`.

## How the facts were established

CPU probe on 2026-12-15 with `/venv/bin/python -I` and `LC_ALL=C.UTF-8` under `/tmp`; the code and the output are in
[yaml-read-unicode-error_code.md](yaml-read-unicode-error_code.md).
