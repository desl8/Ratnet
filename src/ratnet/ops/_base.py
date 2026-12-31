# Copyright (c) 2026 Kevin Pettibone

"""Base class for Ratnet backends."""


class Backend:
    def __init__(self):
        self.name = "base"

    def __repr__(self):
        return f"Backend(name={self.name})"
