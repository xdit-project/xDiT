"""Base classes for typed model requests."""

import json
from pathlib import Path
from typing import Any, Iterator, List, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xfuser.interface.fields import (
    ALLOW_PATHS,
    BASE_DIR,
    ArrayInput,
    annotation_contains,
    array_spec,
    check_array,
)


def _values(value: Any, kind: type) -> Iterator[Any]:
    """The values of type ``kind`` in a field value: the value itself, or items of its lists and dicts."""
    if isinstance(value, kind):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _values(item, kind)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _values(item, kind)


def _check_model_arrays(model: BaseModel, sizes: dict, prefix: str = "") -> None:
    """Check each ``array_field`` of ``model`` and of the models nested in it; ``sizes`` holds named dimensions."""
    for name, field_info in type(model).model_fields.items():
        where = prefix + name
        value = getattr(model, name)
        spec = array_spec(field_info)
        if spec is not None:
            if not annotation_contains(field_info.annotation, ArrayInput):
                raise TypeError(f"{type(model).__name__}.{name} uses array_field but holds no ArrayInput")
            for array in _values(value, ArrayInput):
                check_array(where, array.value, spec, sizes)
        for nested in _values(value, BaseModel):
            # A nested Request checks its own arrays when it validates.
            if not isinstance(nested, Request):
                _check_model_arrays(nested, sizes, f"{where}.")


class Request(BaseModel):
    """One call to a model.

    Subclasses declare the fields of their model. Unknown fields are refused, so a
    misspelled field fails instead of being ignored. Each ``array_field``, also in a list,
    a dict or a nested model, is checked against its declared shape and dtype.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    @model_validator(mode="after")
    def _check_arrays(self) -> "Request":
        _check_model_arrays(self, {})
        return self

    @classmethod
    def parse(cls, data: Any, *, base_dir: Union[str, Path] = ".", allow_paths: bool = False) -> "Request":
        """Validate ``data`` as this request type.

        File paths in ``data`` are refused unless ``allow_paths`` is set; then they are
        resolved against ``base_dir``.
        """
        return cls.model_validate(data, context={BASE_DIR: str(base_dir), ALLOW_PATHS: allow_paths})


def read_request_file(path: Union[str, Path]) -> Any:
    """Read a JSON or YAML request file without validating it."""
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text)
    return json.loads(text)


def seed_field():
    """The usual ``seed`` field of a request that samples."""
    return Field(None, description="Seed for the random sampling in this call. None uses the run seed.")


class GenerationRequest(Request):
    """One image or video generation call of a diffusion model."""

    seed: Optional[int] = seed_field()
    prompt: Union[str, List[str]] = Field(description="Text prompt, or a list of prompts for one batch.")
    negative_prompt: Optional[Union[str, List[str]]] = Field(
        None, description="Negative prompt. None uses the model default."
    )
    height: Optional[int] = Field(None, gt=0, description="Output height in pixels. None uses the model default.")
    width: Optional[int] = Field(None, gt=0, description="Output width in pixels. None uses the model default.")
    num_frames: Optional[int] = Field(None, gt=0, description="Video frames to generate. None uses the model default.")
    num_inference_steps: Optional[int] = Field(None, gt=0, description="Denoising steps. None uses the model default.")
    guidance_scale: Optional[float] = Field(
        None, description="Classifier-free guidance scale. None uses the model default."
    )
