# Code of the probe of yaml-tagged-scalar-errors.md

```bash
cd / && LC_ALL=C.UTF-8 /venv/bin/python -I - <<'EOF'
import io, traceback, yaml
cases = ["!!timestamp abc", "!!timestamp '2020-01-01t'", "!!int _", "!!int ''", "!!int 0o", "!!int 0x_",
         "!!float '.'", "- !!timestamp '2020-01-01 25:00:00'", "x: !!bool maybe", "[!!int _]", "name: !!int _"]
for c in cases:
    for label, src in (("str", c), ("stream", io.StringIO(c))):     # StringIO stands in for open(path)
        try:
            yaml.safe_load(src)
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            print(repr(c), label, type(e).__name__, isinstance(e, yaml.YAMLError), tb.lineno, tb.name, repr(str(e)))
for c in ["!!timestamp abc", "!!int _", "x: !!bool maybe", "!!int 0o"]:
    try:
        yaml.load(c, Loader=yaml.CSafeLoader)                        # libyaml parser, Python constructor
    except Exception as e:
        print(repr(c), "CSafeLoader", type(e).__name__, isinstance(e, yaml.YAMLError))
EOF
```

Output (one line per case; the `stream` lines equal the `str` lines):

```text
'!!timestamp abc' str AttributeError False 325 construct_yaml_timestamp "'NoneType' object has no attribute 'groupdict'"
"!!timestamp '2020-01-01t'" str AttributeError False 325 construct_yaml_timestamp "'NoneType' object has no attribute 'groupdict'"
'!!int _' str IndexError False 241 construct_yaml_int 'string index out of range'
"!!int ''" str IndexError False 241 construct_yaml_int 'string index out of range'
'!!int 0o' str ValueError False 252 construct_yaml_int "invalid literal for int() with base 8: '0o'"
'!!int 0x_' str ValueError False 250 construct_yaml_int "invalid literal for int() with base 16: ''"
"!!float '.'" str ValueError False 292 construct_yaml_float "could not convert string to float: '.'"
"- !!timestamp '2020-01-01 25:00:00'" str ValueError False 350 construct_yaml_timestamp 'hour must be in 0..23'
'x: !!bool maybe' str KeyError False 235 construct_yaml_bool "'maybe'"
'[!!int _]' str IndexError False 241 construct_yaml_int 'string index out of range'
'name: !!int _' str IndexError False 241 construct_yaml_int 'string index out of range'
'!!timestamp abc' CSafeLoader AttributeError False
'!!int _' CSafeLoader IndexError False
'x: !!bool maybe' CSafeLoader KeyError False
'!!int 0o' CSafeLoader ValueError False
```
