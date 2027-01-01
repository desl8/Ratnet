# Copyright (c) 2026 Kevin Pettibone

"""Gradient mode flag and double-backward guard."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Generator

_grad_enabled: bool = True
_in_backward: bool = False


def is_grad_enabled() -> bool:
    return _grad_enabled


def is_in_backward() -> bool:
    return _in_backward


@contextmanager
def no_grad() -> Generator[None, None, None]:
    global _grad_enabled
    old = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = old


@contextmanager
def enable_grad() -> Generator[None, None, None]:
    global _grad_enabled
    old = _grad_enabled
    _grad_enabled = True
    try:
        yield
    finally:
        _grad_enabled = old


@contextmanager
def backward_guard() -> Generator[None, None, None]:
    global _in_backward
    if _in_backward:
        raise RuntimeError("Cannot enter backward pass while already in a backward pass.")
    _in_backward = True
    try:
        yield
    finally:
        _in_backward = False
