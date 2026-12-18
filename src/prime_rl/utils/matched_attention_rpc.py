"""Plain metadata at the fixed diagnostic's strict RPC boundary."""

import math
from functools import wraps


def plain_metadata(value):
    if isinstance(value, str):
        return str.__str__(value)
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite diagnostic RPC metadata")
        return value
    if type(value) is dict:
        return {plain_metadata(key): plain_metadata(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(plain_metadata(item) for item in value)
    raise TypeError(f"Unsupported diagnostic RPC metadata: {type(value).__module__}.{type(value).__qualname__}")


def rpc_metadata(method):
    @wraps(method)
    def call(*args, **kwargs):
        return plain_metadata(method(*args, **kwargs))

    return call
