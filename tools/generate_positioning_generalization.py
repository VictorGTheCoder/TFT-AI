#!/usr/bin/env python3
"""Compatibility command location for the installed TFT-AI package."""
from tft_ai import generalization_corpus as _implementation

globals().update({name: value for name, value in vars(_implementation).items()
                  if not name.startswith("__")})

if __name__ == "__main__":
    _implementation.main()
