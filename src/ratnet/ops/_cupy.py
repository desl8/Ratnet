# Copyright (c) 2026 Kevin Pettibone

"""CuPy backend for Ratnet."""

from __future__ import annotations
from typing import Any
import cupy as cu
from ratnet.ops._base import Backend


class CupyBackend(Backend):
    def __init__(self):
        self.name = "cuda"

    def asarray(self, data: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.array(data, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.zeros(shape, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.ones(shape, dtype=dtype)

    def empty(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.empty(shape, dtype=dtype)

    def randn(
        self, *shape: int, dtype: str | None = None, rng: cu.random.Generator = None
    ) -> cu.ndarray:
        if rng is None:
            rng = cu.random.default_rng()
        return rng.standard_normal(size=shape).astype(dtype)

    def add(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.add(a, b).astype(dtype)

    def sub(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.subtract(a, b).astype(dtype)

    def mul(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.multiply(a, b).astype(dtype)

    def div(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.divide(a, b).astype(dtype)

    def pow(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.power(a, b).astype(dtype)

    def neg(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.negative(a).astype(dtype)

    def exp(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.exp(a).astype(dtype)

    def log(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.log(a).astype(dtype)

    def sqrt(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.sqrt(a).astype(dtype)

    def rsqrt(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.reciprocal(cu.sqrt(a)).astype(dtype)

    def clip(self, a: cu.ndarray, a_min: Any, a_max: Any, dtype: str | None = None) -> cu.ndarray:
        return cu.clip(a, a_min, a_max).astype(dtype)

    def cast(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return a.astype(dtype)

    def where(
        self, condition: cu.ndarray, x: cu.ndarray, y: cu.ndarray, dtype: str | None = None
    ) -> cu.ndarray:
        return cu.where(condition, x, y).astype(dtype)

    def sum(self, a: cu.ndarray, axis=None, dtype: str | None = None) -> cu.ndarray:
        return cu.sum(a, axis=axis).astype(dtype)

    def mean(self, a: cu.ndarray, axis=None, dtype: str | None = None) -> cu.ndarray:
        return cu.mean(a, axis=axis).astype(dtype)

    def max(self, a: cu.ndarray, axis=None, dtype: str | None = None) -> cu.ndarray:
        return cu.max(a, axis=axis).astype(dtype)

    def min(self, a: cu.ndarray, axis=None, dtype: str | None = None) -> cu.ndarray:
        return cu.min(a, axis=axis).astype(dtype)

    def matmul(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.matmul(a, b).astype(dtype)

    def reshape(
        self, a: cu.ndarray, shape: tuple[int, ...], dtype: str | None = None
    ) -> cu.ndarray:
        return cu.reshape(a, shape).astype(dtype)

    def transpose(self, a: cu.ndarray, axes=None, dtype: str | None = None) -> cu.ndarray:
        return cu.transpose(a, axes=axes).astype(dtype)

    def concat(self, arrays: list[cu.ndarray], axis=0, dtype: str | None = None) -> cu.ndarray:
        return cu.concatenate(arrays, axis=axis).astype(dtype)

    def getitem(self, a: cu.ndarray, index: Any, dtype: str | None = None) -> cu.ndarray:
        return a[index].astype(dtype)

    def scatter_add(
        self, a: cu.ndarray, index: Any, values: cu.ndarray, dtype: str | None = None
    ) -> cu.ndarray:
        cu.add.at(a, index, values)
        return a.astype(dtype)

    def synchronize(self) -> None:
        cu.cuda.Stream.null.synchronize()
