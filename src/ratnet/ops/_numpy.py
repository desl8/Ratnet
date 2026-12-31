# Copyright (c) 2026 Kevin Pettibone

"""NumPy backend for Ratnet."""

from __future__ import annotations
from typing import Any
import numpy as np
from ratnet.ops._base import Backend
from ratnet.device import get_default_dtype


def _cast(a: np.ndarray, dtype: str | None = None) -> np.ndarray:
    return a.astype(dtype) if dtype is not None else a


class NumpyBackend(Backend):
    def __init__(self) -> None:
        self.name = "cpu"

    def asarray(self, data: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.array(data, dtype=dtype or get_default_dtype())

    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.zeros(shape, dtype=dtype or get_default_dtype())

    def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.ones(shape, dtype=dtype or get_default_dtype())

    def empty(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.empty(shape, dtype=dtype or get_default_dtype())

    def randn(
        self, *shape: int, dtype: str | None = None, rng: np.random.Generator = None
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        return _cast(rng.standard_normal(size=shape), dtype or get_default_dtype())

    def add(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.add(a, b), dtype)

    def sub(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.subtract(a, b), dtype)

    def mul(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.multiply(a, b), dtype)

    def div(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.divide(a, b), dtype)

    def pow(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.power(a, b), dtype)

    def neg(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.negative(a), dtype)

    def exp(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.exp(a), dtype)

    def log(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.log(a), dtype)

    def sqrt(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.sqrt(a), dtype)

    def rsqrt(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.reciprocal(np.sqrt(a)), dtype)

    def clip(self, a: np.ndarray, a_min: Any, a_max: Any, dtype: str | None = None) -> np.ndarray:
        return _cast(np.clip(a, a_min, a_max), dtype)

    def cast(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(a, dtype)

    def where(
        self, condition: np.ndarray, x: np.ndarray, y: np.ndarray, dtype: str | None = None
    ) -> np.ndarray:
        return _cast(np.where(condition, x, y), dtype)

    def sum(self, a: np.ndarray, axis: int | None = None, dtype: str | None = None) -> np.ndarray:
        return _cast(np.sum(a, axis=axis), dtype)

    def mean(self, a: np.ndarray, axis: int | None = None, dtype: str | None = None) -> np.ndarray:
        return _cast(np.mean(a, axis=axis), dtype)

    def max(self, a: np.ndarray, axis: int | None = None, dtype: str | None = None) -> np.ndarray:
        return _cast(np.max(a, axis=axis), dtype)

    def min(self, a: np.ndarray, axis: int | None = None, dtype: str | None = None) -> np.ndarray:
        return _cast(np.min(a, axis=axis), dtype)

    def softmax(self, a: np.ndarray, axis: int = -1, dtype: str | None = None) -> np.ndarray:
        m = np.max(a, axis=axis, keepdims=True)
        s = np.exp(a - m)
        s /= np.sum(s, axis=axis, keepdims=True)
        return _cast(s, dtype)

    def matmul(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return _cast(np.matmul(a, b), dtype)

    def reshape(
        self, a: np.ndarray, shape: tuple[int, ...], dtype: str | None = None
    ) -> np.ndarray:
        return _cast(np.reshape(a, shape), dtype)

    def transpose(
        self, a: np.ndarray, axes: tuple[int, ...] | None = None, dtype: str | None = None
    ) -> np.ndarray:
        return _cast(np.transpose(a, axes=axes), dtype)

    def concat(
        self, arrays: list[np.ndarray], axis: int = 0, dtype: str | None = None
    ) -> np.ndarray:
        return _cast(np.concatenate(arrays, axis=axis), dtype)

    def getitem(self, a: np.ndarray, index: Any, dtype: str | None = None) -> np.ndarray:
        return _cast(a[index], dtype)

    def scatter_add(
        self, a: np.ndarray, index: Any, values: np.ndarray, dtype: str | None = None
    ) -> np.ndarray:
        out = a.copy()
        np.add.at(out, index, values)
        return _cast(out, dtype)

    def synchronize(self) -> None:
        pass
