import json
from enum import Enum
from typing import Any, Self

from plyllm.message import LLMToolCall

MILLION = 1_000_000


class ExtendedEnum(Enum):
    @classmethod
    def from_value(cls, value: str | int) -> Self | None:
        return next((e for e in cls if str(e.value).lower() == str(value).lower()), None)

    @classmethod
    def values(cls) -> list[str]:
        return [item.value for item in cls]

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return self.__str__()


def to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("true", "True", "1", "yes", "Yes", "YES", "y", "Y"):
        return True
    if value in ("false", "False", "0", "no", "No", "NO", "n", "N"):
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def extract_params(param_string: str) -> dict[str, str]:
    return {k: v for k, v in (param.split("=") for param in param_string.split(",") if param)}


def parse_tool_arguments(name: str, text: str | None) -> dict[str, Any]:
    # the arguments of a call as the model wrote them. Text that is not a JSON object is the model's failure to call the tool, not a transport failure
    try:
        arguments = json.loads(text or "{}")
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        raise ValueError(f"the arguments of the call to {name} are not a JSON object: {text!r}")
    return arguments


def call_id_of(call: LLMToolCall) -> str:
    # a provider that pairs a result with its call by id needs one, and the ones that need it give every call one
    if call.id is None:
        raise ValueError(f"the call of tool {call.name} has no id, which this provider needs to pair it with its result")
    return call.id
