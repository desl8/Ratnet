# Copyright (c) 2026 Kevin Pettibone

"""Operations for Ratnet."""

from typing import Any, Sequence
from ratnet.device import get_backend

Array = Any


def _backend() -> Any:
    return get_backend()


def asarray(self, data: Array, dtype: str | None = None) -> Array:
    return _backend().asarray(data, dtype=dtype)


def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> Array:
    return _backend().zeros(shape, dtype=dtype)


def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> Array:
    return _backend().ones(shape, dtype=dtype)


def empty(self, shape: tuple[int, ...], dtype: str | None = None) -> Array:
    return _backend().empty(shape, dtype=dtype)


def randn(self, *shape: int, dtype: str | None = None, rng: Any = None) -> Array:
    return _backend().randn(*shape, dtype=dtype, rng=rng)


def add(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().add(a, b, dtype=dtype)


def sub(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().sub(a, b, dtype=dtype)


def mul(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().mul(a, b, dtype=dtype)


def div(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().div(a, b, dtype=dtype)


def pow(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().pow(a, b, dtype=dtype)


def neg(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().neg(a, dtype=dtype)


def exp(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().exp(a, dtype=dtype)


def log(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().log(a, dtype=dtype)


def sqrt(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().sqrt(a, dtype=dtype)


def rsqrt(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().rsqrt(a, dtype=dtype)


def clip(self, a: Array, a_min: Any, a_max: Any, dtype: str | None = None) -> Array:
    return _backend().clip(a, a_min, a_max, dtype=dtype)


def cast(self, a: Array, dtype: str | None = None) -> Array:
    return _backend().cast(a, dtype=dtype)


def where(self, condition: Array, x: Array, y: Array, dtype: str | None = None) -> Array:
    return _backend().where(condition, x, y, dtype=dtype)


def sum(self, a: Array, axis: int | None = None, dtype: str | None = None) -> Array:
    return _backend().sum(a, axis=axis, dtype=dtype)


def mean(self, a: Array, axis: int | None = None, dtype: str | None = None) -> Array:
    return _backend().mean(a, axis=axis, dtype=dtype)


def max(self, a: Array, axis: int | None = None, dtype: str | None = None) -> Array:
    return _backend().max(a, axis=axis, dtype=dtype)


def min(self, a: Array, axis: int | None = None, dtype: str | None = None) -> Array:
    return _backend().min(a, axis=axis, dtype=dtype)


def softmax(self, a: Array, axis: int = -1, dtype: str | None = None) -> Array:
    return _backend().softmax(a, axis=axis, dtype=dtype)


def matmul(self, a: Array, b: Array, dtype: str | None = None) -> Array:
    return _backend().matmul(a, b, dtype=dtype)


def reshape(self, a: Array, shape: tuple[int, ...], dtype: str | None = None) -> Array:
    return _backend().reshape(a, shape, dtype=dtype)


def transpose(
    self, a: Array, axes: tuple[int, ...] | None = None, dtype: str | None = None
) -> Array:
    return _backend().transpose(a, axes=axes, dtype=dtype)


def concat(self, arrays: list[Array], axis: int = 0, dtype: str | None = None) -> Array:
    return _backend().concat(arrays, axis=axis, dtype=dtype)


def getitem(self, a: Array, index: Any, dtype: str | None = None) -> Array:
    return _backend().getitem(a, index, dtype=dtype)


def scatter_add(self, a: Array, index: Any, values: Array, dtype: str | None = None) -> Array:
    return _backend().scatter_add(a, index, values, dtype=dtype)


def synchronize(self) -> None:
    return _backend().synchronize()
