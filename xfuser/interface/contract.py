"""The interface that a model declares, and the tools that read it."""

import dataclasses
import enum
import types
import typing
from typing import Annotated, Any, Dict, List, Optional, Tuple, Type, Union

from pydantic import BaseModel, Field, TypeAdapter

from xfuser.interface.fields import ArrayInput, ImageInput, VideoInput, annotation_contains, array_spec
from xfuser.interface.outputs import OutputItem
from xfuser.interface.request import Request


# Options of the v2 config's parallel section that a model may support. A v2 deployment
# does not support data_parallel_degree above 1, so it is not listed.
PARALLEL_OPTIONS = (
    "ulysses_degree",
    "ring_degree",
    "tensor_parallel_degree",
    "fully_shard_degree",
    "use_cfg_parallel",
)


@dataclasses.dataclass(frozen=True)
class OutputSpec:
    """One output that a model returns."""

    name: str
    type: Type[OutputItem]
    description: str
    # True when the output is only present for some requests (for example text that a
    # request asks for).
    optional: bool = False


TASK_FIELD = "task"


def _task_of(request_type: Type[Request]) -> str:
    field_info = request_type.model_fields.get(TASK_FIELD)
    values = typing.get_args(field_info.annotation) if field_info is not None else ()
    if field_info is None or typing.get_origin(field_info.annotation) is not typing.Literal or len(values) != 1:
        raise TypeError(f"{request_type.__name__} is a task variant, so it needs a field task: Literal['<name>']")
    return values[0]


@dataclasses.dataclass(frozen=True)
class ModelInterface:
    """What a model takes and returns.

    ``request_type`` is one self-contained call. A model with several tasks gives a tuple of
    request types instead; each has a ``task: Literal["<name>"]`` field, and the ``task``
    value of a request selects its type. A model that keeps state between calls (a
    closed-loop policy) also sets ``session_type``, the options to open a session, and
    ``step_type``, one call within a session.
    """

    summary: str
    request_type: Union[Type[Request], Tuple[Type[Request], ...]]
    outputs: Tuple[OutputSpec, ...]
    session_type: Optional[Type[Request]] = None
    step_type: Optional[Type[Request]] = None

    def __post_init__(self) -> None:
        if (self.session_type is None) != (self.step_type is None):
            raise ValueError("A model with sessions declares both session_type and step_type")
        if self.has_tasks:
            if not self.request_type:
                raise ValueError("A model with tasks declares at least one request type")
            tasks = [_task_of(variant) for variant in self.request_type]
            repeated = sorted({task for task in tasks if tasks.count(task) > 1})
            if repeated:
                raise ValueError(f"Task names repeat: {repeated}")

    @property
    def supports_sessions(self) -> bool:
        return self.step_type is not None

    @property
    def has_tasks(self) -> bool:
        return isinstance(self.request_type, tuple)

    def tasks(self) -> Dict[str, Type[Request]]:
        """The request type of each task, or ``{"": request_type}`` for a model without tasks."""
        if not self.has_tasks:
            return {"": self.request_type}
        return {_task_of(variant): variant for variant in self.request_type}

    def parse_request(self, data: Any, *, base_dir: Any = ".", allow_paths: bool = False) -> Request:
        """Validate one request; for a model with tasks, its ``task`` field selects the type.

        File paths in ``data`` are refused unless ``allow_paths`` is set (see ``Request.parse``).
        """
        if not self.has_tasks:
            return self.request_type.parse(data, base_dir=base_dir, allow_paths=allow_paths)
        tasks = self.tasks()
        task = data.get(TASK_FIELD) if isinstance(data, dict) else None
        if not isinstance(task, str) or task not in tasks:
            raise ValueError(f"{TASK_FIELD}: expected one of {sorted(tasks)}, got {task!r}")
        return tasks[task].parse(data, base_dir=base_dir, allow_paths=allow_paths)

    def request_types(self) -> Dict[str, Type[Request]]:
        """Every request type, keyed by ``request`` (``request <task>`` per task), ``session`` and ``step``."""
        types = {("request " + task).strip(): variant for task, variant in self.tasks().items()}
        if self.supports_sessions:
            types["session"] = self.session_type
            types["step"] = self.step_type
        return types

    def json_schemas(self) -> Dict[str, dict]:
        """JSON Schema of the request (a union keyed on ``task`` for a model with tasks), session and step."""
        if self.has_tasks:
            union = Annotated[Union[self.request_type], Field(discriminator=TASK_FIELD)]
            schemas = {"request": TypeAdapter(union).json_schema()}
        else:
            schemas = {"request": self.request_type.model_json_schema()}
        if self.supports_sessions:
            schemas["session"] = self.session_type.model_json_schema()
            schemas["step"] = self.step_type.model_json_schema()
        return schemas


def _type_name(annotation: Any) -> str:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union or origin is types.UnionType:
        names = [_type_name(arg) for arg in args if arg is not type(None)]
        suffix = " | None" if type(None) in args else ""
        return " | ".join(names) + suffix
    if origin is typing.Literal:
        return " | ".join(repr(arg) for arg in args)
    if origin in (list, List):
        return f"list[{_type_name(args[0])}]" if args else "list"
    if origin in (dict, Dict):
        return f"dict[{_type_name(args[0])}, {_type_name(args[1])}]" if args else "dict"
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return " | ".join(repr(member.value) for member in annotation)
    if annotation is ArrayInput:
        return "array"
    if annotation is ImageInput:
        return "image"
    if annotation is VideoInput:
        return "video"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation.__name__
    return getattr(annotation, "__name__", str(annotation))


def _nested_models(annotation: Any) -> List[Type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and not issubclass(annotation, Request):
        return [annotation]
    found = []
    for arg in typing.get_args(annotation):
        found.extend(_nested_models(arg))
    return found


def _field_lines(model: Type[BaseModel], indent: str = "  ") -> List[str]:
    lines = []
    nested: List[Type[BaseModel]] = []
    for name, field_info in model.model_fields.items():
        if field_info.is_required():
            requirement = "required"
        else:
            requirement = f"default {field_info.get_default(call_default_factory=True)!r}"
        lines.append(f"{indent}{name}: {_type_name(field_info.annotation)}  ({requirement})")
        if field_info.description:
            lines.append(f"{indent}    {field_info.description}")
        spec = array_spec(field_info)
        if spec:
            facts = [f"shape {tuple(spec['shape'])}", f"unit {spec['unit']}"]
            for key, label in (("dtype", "dtype"), ("frame", "frame"), ("rate_hz", "rate Hz")):
                if key in spec:
                    facts.append(f"{label} {spec[key]}")
            lines.append(f"{indent}    " + ", ".join(facts))
        for constraint in field_info.metadata:
            lines.append(f"{indent}    constraint: {constraint}")
        nested.extend(model for model in _nested_models(field_info.annotation) if model not in nested)
    for model_type in nested:
        lines.append(f"{indent}{model_type.__name__}:")
        lines.extend(_field_lines(model_type, indent + "    "))
    return lines


def describe(model_name: str, model_cls: Any) -> str:
    """Human-readable description of what a model takes and returns."""
    interface: ModelInterface = model_cls.interface
    lines = [f"{model_name}", f"  {interface.summary}", ""]
    titles = {
        "request": "Request (one self-contained call; `xdit run --request`, POST /v1/infer)",
        "session": "Session options (POST /v1/sessions)",
        "step": "Session step (one call within a session; POST /v1/sessions/<id>/step)",
    }
    if interface.has_tasks:
        lines.append(f"Tasks: {', '.join(interface.tasks())}. The task field of a request selects its fields.")
        lines.append("")
    for key, request_type in interface.request_types().items():
        if key.startswith("request "):
            title = f"Request, task {key.split(' ', 1)[1]!r} (`xdit run --request`, POST /v1/infer)"
        else:
            title = titles[key]
        doc = (request_type.__doc__ or "").strip().splitlines()
        lines.append(title + ":" + (f"  {doc[0]}" if doc else ""))
        lines.extend(_field_lines(request_type))
        lines.append("")
    lines.append("Outputs:")
    for output in interface.outputs:
        optional = ", optional" if output.optional else ""
        lines.append(f"  {output.name}: {output.type.kind}{optional}")
        lines.append(f"      {output.description}")
        lines.append(f"      ({output.type.summary})")
    lines.append("")
    capabilities = getattr(model_cls, "capabilities", None)
    if capabilities is not None:
        supported = [name for name in PARALLEL_OPTIONS if getattr(capabilities, name, False)]
        lines.append("Parallel options (parallel section of the config): " + (", ".join(supported) or "none"))
    return "\n".join(lines).rstrip() + "\n"


def documentation_problems(interface: ModelInterface) -> List[str]:
    """Missing facts in an interface: undocumented fields, arrays without shape or unit."""
    problems = []

    def check(model: Type[BaseModel], prefix: str, seen: set) -> None:
        if model in seen:
            return
        seen.add(model)
        for name, field_info in model.model_fields.items():
            where = f"{prefix}.{name}"
            if not field_info.description:
                problems.append(f"{where}: no description")
            if annotation_contains(field_info.annotation, ArrayInput) and array_spec(field_info) is None:
                problems.append(f"{where}: array field without array_field() shape and unit")
            for nested in _nested_models(field_info.annotation):
                check(nested, f"{prefix}.{nested.__name__}", seen)

    for key, request_type in interface.request_types().items():
        if not (request_type.__doc__ or "").strip():
            problems.append(f"{key} ({request_type.__name__}): no docstring")
        check(request_type, key, set())
    names = [output.name for output in interface.outputs]
    for output in interface.outputs:
        if not output.description:
            problems.append(f"output {output.name}: no description")
        if names.count(output.name) > 1:
            problems.append(f"output {output.name}: declared more than once")
    return problems
