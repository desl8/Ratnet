"""Device module for Ratnet."""

# src/ratnet/device.py
import importlib

_DEFAULT_DEVICE = "cpu"
_DEFAULT_DTYPE = "float32"
_backends = {}

def get_backend(device: str = None):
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

def synchronize(device: str = None):
    if (device or _DEFAULT_DEVICE) == "cuda":
        get_backend("cuda").synchronize()