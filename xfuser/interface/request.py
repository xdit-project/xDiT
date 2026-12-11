"""Base classes for typed model requests."""

import json
from pathlib import Path
from typing import Any, List, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xfuser.interface.fields import ALLOW_PATHS, BASE_DIR, ArrayInput, array_spec, check_array


class Request(BaseModel):
    """One call to a model.

    Subclasses declare the fields of their model. Unknown fields are refused, so a
    misspelled field fails instead of being ignored. Each ``array_field`` is checked
    against its declared shape and dtype.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    @model_validator(mode="after")
    def _check_arrays(self) -> "Request":
        sizes: dict = {}
        for name, field_info in type(self).model_fields.items():
            spec = array_spec(field_info)
            value = getattr(self, name)
            if spec is None or value is None:
                continue
            if not isinstance(value, ArrayInput):
                raise TypeError(f"{type(self).__name__}.{name} uses array_field but is not an ArrayInput")
            check_array(name, value.value, spec, sizes)
        return self

    @classmethod
    def parse(cls, data: Any, *, base_dir: Union[str, Path] = ".", allow_paths: bool = True) -> "Request":
        """Validate ``data`` as this request type, resolving file paths against ``base_dir``."""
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
