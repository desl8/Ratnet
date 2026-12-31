# Copyright (c) 2026 Kevin Pettibone

"""NumPy backend for Ratnet."""

from __future__ import annotations
from typing import Any
import numpy as np
from ratnet.ops._base import Backend


class NumpyBackend(Backend):
    def __init__(self):
        self.name = "cpu"

    def asarray(self, data: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.array(data, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.ones(shape, dtype=dtype)

    def empty(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.empty(shape, dtype=dtype)

    def randn(
        self, *shape: int, dtype: str | None = None, rng: np.random.Generator = None
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        return rng.standard_normal(size=shape).astype(dtype)

    def add(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.add(a, b).astype(dtype)

    def sub(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.subtract(a, b).astype(dtype)

    def mul(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.multiply(a, b).astype(dtype)

    def div(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.divide(a, b).astype(dtype)

    def pow(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.power(a, b).astype(dtype)

    def neg(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.negative(a).astype(dtype)

    def exp(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.exp(a).astype(dtype)

    def log(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.log(a).astype(dtype)

    def sqrt(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.sqrt(a).astype(dtype)

    def rsqrt(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.reciprocal(np.sqrt(a)).astype(dtype)

    def clip(self, a: np.ndarray, a_min: Any, a_max: Any, dtype: str | None = None) -> np.ndarray:
        return np.clip(a, a_min, a_max).astype(dtype)

    def cast(self, a: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return a.astype(dtype)

    def where(
        self, condition: np.ndarray, x: np.ndarray, y: np.ndarray, dtype: str | None = None
    ) -> np.ndarray:
        return np.where(condition, x, y).astype(dtype)

    def sum(self, a: np.ndarray, axis=None, dtype: str | None = None) -> np.ndarray:
        return np.sum(a, axis=axis).astype(dtype)

    def mean(self, a: np.ndarray, axis=None, dtype: str | None = None) -> np.ndarray:
        return np.mean(a, axis=axis).astype(dtype)

    def max(self, a: np.ndarray, axis=None, dtype: str | None = None) -> np.ndarray:
        return np.max(a, axis=axis).astype(dtype)

    def min(self, a: np.ndarray, axis=None, dtype: str | None = None) -> np.ndarray:
        return np.min(a, axis=axis).astype(dtype)

    def matmul(self, a: np.ndarray, b: np.ndarray, dtype: str | None = None) -> np.ndarray:
        return np.matmul(a, b).astype(dtype)

    def reshape(
        self, a: np.ndarray, shape: tuple[int, ...], dtype: str | None = None
    ) -> np.ndarray:
        return np.reshape(a, shape).astype(dtype)

    def transpose(self, a: np.ndarray, axes=None, dtype: str | None = None) -> np.ndarray:
        return np.transpose(a, axes=axes).astype(dtype)

    def concat(self, arrays: list[np.ndarray], axis=0, dtype: str | None = None) -> np.ndarray:
        return np.concatenate(arrays, axis=axis).astype(dtype)

    def getitem(self, a: np.ndarray, index: Any, dtype: str | None = None) -> np.ndarray:
        return a[index].astype(dtype)

    def scatter_add(
        self, a: np.ndarray, index: Any, values: np.ndarray, dtype: str | None = None
    ) -> np.ndarray:
        np.add.at(a, index, values)
        return a.astype(dtype)

    def synchronize(self) -> None:
        pass
