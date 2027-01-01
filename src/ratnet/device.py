# Copyright (c) 2026 Kevin Pettibone

"""Device module for Ratnet."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ops._numpy import NumpyBackend
    from .ops._cupy import CupyBackend

_DEFAULT_DEVICE = "cpu"
_DEFAULT_DTYPE = "float32"
_backends = {}


def get_backend(device: str | None = None) -> NumpyBackend | CupyBackend:
    device = device or _DEFAULT_DEVICE
    if device not in _backends:
        if device == "cpu":
            from .ops._numpy import NumpyBackend

            _backends[device] = NumpyBackend()
        elif device == "cuda":
            from .ops._cupy import CupyBackend

            _backends[device] = CupyBackend()
        else:
            raise ValueError(f"Unsupported device: {device}")
    return _backends[device]


def synchronize(device: str = None) -> None:
    if (device or _DEFAULT_DEVICE) == "cuda":
        get_backend("cuda").synchronize()


def get_default_device() -> str:
    return _DEFAULT_DEVICE


def get_default_dtype() -> str:
    return _DEFAULT_DTYPE
