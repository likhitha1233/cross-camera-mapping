"""crossview: track players in two camera views and match them one-to-one.

The package is import-light on purpose: torch, ultralytics and timm are only
imported inside the functions that need them, so tests and CI can run without
the heavy stack.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
