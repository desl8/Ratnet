# Copyright (c) 2026 Kevin Pettibone

"""Tensor class for Ratnet."""

from __future__ import annotations
from typing import Any

from . import ops
from .context import is_grad_enabled
from .device import get_backend, get_default_device, get_default_dtype

_FLOAT_DTYPES = ("float16", "float32", "float64")

ArrayLike = Any


class Tensor:
    __slots__ = ("_data", "_device", "requires_grad", "grad", "_parents", "_backward_fn")

    def __init__(
        self,
        data: ArrayLike | None = None,
        dtype: str | None = None,
        device: str | None = None,
        requires_grad: bool = False,
    ) -> None:
        self._device = device or get_default_device()
        backend = get_backend(self._device)
        self._data = backend.asarray(
            data if data is not None else [], dtype=dtype or get_default_dtype()
        )
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = []
        self._backward_fn = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def device(self) -> str:
        return self._device

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(self._data.size)

    def __repr__(self) -> str:
        body = repr(self._data) if self.size <= 1000 else "<Array too large>"
        return f"Tensor({body}, shape={self.shape}, device={self.device}, requires_grad={self.requires_grad})"
