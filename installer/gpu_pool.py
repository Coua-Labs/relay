"""Compatibility import for notebooks written before Relay 0.7."""
if __package__:
    from .relay import *
else:
    from relay import *
