# Copyright (c) 2026 Kevin Pettibone

"""CuPy backend for Ratnet."""

from __future__ import annotations
from typing import Any
import cupy as cu
from ratnet.ops._base import Backend
from ratnet.device import get_default_dtype


def _cast(a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
    return a.astype(dtype) if dtype is not None else a


class CupyBackend(Backend):
    def __init__(self) -> None:
        self.name = "cuda"

    def asarray(self, data: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return cu.array(data, dtype=dtype or get_default_dtype())

    def zeros(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.zeros(shape, dtype=dtype or get_default_dtype())

    def ones(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.ones(shape, dtype=dtype or get_default_dtype())

    def empty(self, shape: tuple[int, ...], dtype: str | None = None) -> cu.ndarray:
        return cu.empty(shape, dtype=dtype or get_default_dtype())

    def randn(
        self, *shape: int, dtype: str | None = None, rng: cu.random.Generator = None
    ) -> cu.ndarray:
        if rng is None:
            rng = cu.random.default_rng()
        return _cast(rng.standard_normal(size=shape), dtype or get_default_dtype())

    def add(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.add(a, b), dtype)

    def sub(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.subtract(a, b), dtype)

    def mul(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.multiply(a, b), dtype)

    def div(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.divide(a, b), dtype)

    def pow(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.power(a, b), dtype)

    def neg(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.negative(a), dtype)

    def exp(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.exp(a), dtype)

    def log(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.log(a), dtype)

    def sqrt(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.sqrt(a), dtype)

    def rsqrt(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.reciprocal(cu.sqrt(a)), dtype)

    def clip(self, a: cu.ndarray, a_min: Any, a_max: Any, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.clip(a, a_min, a_max), dtype)

    def cast(self, a: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(a, dtype)

    def where(
        self, condition: cu.ndarray, x: cu.ndarray, y: cu.ndarray, dtype: str | None = None
    ) -> cu.ndarray:
        return _cast(cu.where(condition, x, y), dtype)

    def sum(self, a: cu.ndarray, axis: int | None = None, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.sum(a, axis=axis, keepdims=False), dtype)

    def mean(self, a: cu.ndarray, axis: int | None = None, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.mean(a, axis=axis), dtype)

    def max(self, a: cu.ndarray, axis: int | None = None, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.max(a, axis=axis), dtype)

    def min(self, a: cu.ndarray, axis: int | None = None, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.min(a, axis=axis), dtype)

    def softmax(self, a: cu.ndarray, axis: int = -1, dtype: str | None = None) -> cu.ndarray:
        m = cu.max(a, axis=axis, keepdims=True)
        s = cu.exp(a - m)
        s /= cu.sum(s, axis=axis, keepdims=True)
        return _cast(s, dtype)

    def matmul(self, a: cu.ndarray, b: cu.ndarray, dtype: str | None = None) -> cu.ndarray:
        return _cast(cu.matmul(a, b), dtype)

    def reshape(
        self, a: cu.ndarray, shape: tuple[int, ...], dtype: str | None = None
    ) -> cu.ndarray:
        return _cast(cu.reshape(a, shape), dtype)

    def transpose(
        self, a: cu.ndarray, axes: tuple[int, ...] | None = None, dtype: str | None = None
    ) -> cu.ndarray:
        return _cast(cu.transpose(a, axes=axes), dtype)

    def concat(
        self, arrays: list[cu.ndarray], axis: int = 0, dtype: str | None = None
    ) -> cu.ndarray:
        return _cast(cu.concatenate(arrays, axis=axis), dtype)

    def getitem(self, a: cu.ndarray, index: Any, dtype: str | None = None) -> cu.ndarray:
        return _cast(a[index], dtype)

    def scatter_add(
        self, a: cu.ndarray, index: Any, values: cu.ndarray, dtype: str | None = None
    ) -> cu.ndarray:
        out = a.copy()
        cu.add.at(out, index, values)
        return _cast(out, dtype)

    def synchronize(self) -> None:
        cu.cuda.Stream.null.synchronize()
