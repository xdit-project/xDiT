# Experiment for [owner-probe-hidden-writes.md](owner-probe-hidden-writes.md)

Run with `python -I -B` on CPU.

```python
class State(dict):
    def get(self, key, default=None):
        return default if key == "fn" else super().get(key, default)

class Owner:
    pass

o = Owner()
original = lambda: "original"
o.__dict__ = state = State(fn=original)
marker = object()
before = vars(o).get("fn", marker)
wrapper = lambda: "wrapper"
object.__setattr__(o, "fn", wrapper)
print(vars(o) is state, before is marker, vars(o).get("fn") is wrapper,
      vars(o).get("fn", marker) is before, o.fn(), dict.get(state, "fn") is wrapper)

class Meta(type):
    def __getattribute__(cls, name):
        if name == "__set__":
            raise AttributeError(name)
        return super().__getattribute__(name)

class Field(metaclass=Meta):
    def __get__(self, obj, owner):
        return obj.value
    def __set__(self, obj, value):
        obj.value = value

class Model:
    fn = Field()

m = Model()
m.value = original
print(hasattr(Field, "__set__"), hasattr(Field, "__delete__"), "__set__" in vars(Field))
object.__setattr__(m, "fn", wrapper)
print("fn" in vars(m), m.fn(), m.value is wrapper)
```
