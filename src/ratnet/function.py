# Copyright (c) 2026 Kevin Pettibone

"""
Function module for Ratnet
Originally in the RatGrad module, but it has since been assimilated into Ratnet.
"""

from typing import Any, Tuple

from .tensor import Tensor
from .context import is_grad_enabled


class Context:
    def __init__(self):
        self.saved: Any = None


class Function:
    """Magical backpropogation inheritance thingy :3"""

    @staticmethod
    def forward(ctx: Context, *args, **kwargs) -> Any:
        raise NotImplementedError()

    @staticmethod
    def backward(ctx: Context, *args, **kwargs) -> Any:
        raise NotImplementedError


class Add(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Any:
        return a + b

    @staticmethod
    def backward(ctx: Context, grad_output: Any) -> Tuple[Any, Any]:
        a, b = ctx.saved
        return grad_output, grad_output
    
def apply(fn: Function, *inputs: Tensor) -> Any:
    ctx = Context()
    raw = fn.forward(ctx, *inputs)
    out = Tensor(raw)
    needs_grad = is_grad_enabled() and any(t.requires_grad for t in inputs)
    if needs_grad:
        out.requires_grad = True
        out._parents = list(inputs)
        out._backward_fn = lambda g: fn.backward(ctx, g)
    return out
