"""Request files for `xdit run`.

A request file (JSON or YAML) holds one of:

- one request: a mapping with the fields of the model's request type;
- several requests: a list of such mappings, run one after the other;
- an episode, for a model with sessions: ``{"session": {...options...}, "steps": [...]}``.
  The engine opens a session with the options, runs each step in it, then closes it.

A request file may name files (images, arrays, videos); their paths are relative to the
directory of the request file.
"""

import dataclasses
import uuid
from pathlib import Path
from typing import Any, List, Optional, Union

from xfuser.engine.engine import CloseSession, Infer, OpenSession, Step
from xfuser.interface.contract import ModelInterface
from xfuser.interface.request import read_request_file

EPISODE_KEYS = frozenset({"session", "steps"})


@dataclasses.dataclass
class Plan:
    """The calls of one pass over a request file."""

    # Each entry is an Infer, or an episode: a list of OpenSession, Step..., CloseSession.
    entries: List[Any]

    def calls(self) -> int:
        """Model calls in one pass (Infer and Step commands)."""
        count = 0
        for entry in self.entries:
            count += sum(isinstance(c, Step) for c in entry) if isinstance(entry, list) else 1
        return count


def _is_episode(data: Any) -> bool:
    """An episode has only the keys session and steps, and has session or a list of steps.

    A request whose only field is named steps, such as ``{"steps": 3}``, is not an episode.
    """
    if not isinstance(data, dict) or not set(data) <= EPISODE_KEYS:
        return False
    return "session" in data or isinstance(data.get("steps"), list)


def build_plan(data: Any, interface: ModelInterface, base_dir: Union[str, Path] = ".") -> Plan:
    """Validate the contents of a request file and turn it into engine commands.

    The requests can name files; their paths are relative to ``base_dir``.
    """
    items = data if isinstance(data, list) else [data]
    if not items:
        raise ValueError("The request file is empty")
    entries: List[Any] = []
    for index, item in enumerate(items):
        where = f"request {index}" if isinstance(data, list) else "request"
        if _is_episode(item):
            if not interface.supports_sessions:
                raise ValueError(f"{where}: this model has no sessions, so a request file cannot hold steps")
            steps = item.get("steps")
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"{where}: steps is a non-empty list")
            session_id = uuid.uuid4().hex
            options = interface.session_type.parse(item.get("session") or {}, base_dir=base_dir, allow_paths=True)
            episode: List[Any] = [OpenSession(session_id, options)]
            for step in steps:
                episode.append(Step(session_id, interface.step_type.parse(step, base_dir=base_dir, allow_paths=True)))
            episode.append(CloseSession(session_id))
            entries.append(episode)
        elif isinstance(item, dict):
            entries.append(Infer(interface.parse_request(item, base_dir=base_dir, allow_paths=True)))
        else:
            raise ValueError(f"{where}: expected a mapping, got {type(item).__name__}")
    return Plan(entries)


def load_plan(path: Union[str, Path], interface: ModelInterface) -> Plan:
    path = Path(path)
    return build_plan(read_request_file(path), interface, base_dir=path.parent)


def fresh_session_ids(plan: Plan) -> Plan:
    """A copy of ``plan`` whose episodes use new session ids, for a repeated pass."""
    entries: List[Any] = []
    for entry in plan.entries:
        if not isinstance(entry, list):
            entries.append(entry)
            continue
        session_id: Optional[str] = uuid.uuid4().hex
        entries.append([dataclasses.replace(command, session_id=session_id) for command in entry])
    return Plan(entries)
