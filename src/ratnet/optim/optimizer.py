from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..tensor import Tensor
    
ParamsT = Iterable[Tensor] | Iterable[dict[str, Any]]
StateEntry = dict[str, Any]

class Optimizer:
    def __init__(self, params, defaults: dict):
        self.defaults = defaults
        self.param_groups = [] 
        self.learning_rate = defaults.get('learning_rate', 0.01)

    def step(self, params, grads):
        for param, grad in zip(params, grads):
            param -= self.learning_rate * grad