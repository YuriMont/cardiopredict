"""Ponto de entrada para `PYTHONPATH=src uv run python -m models.train`."""

from __future__ import annotations

from models.train.cli import main

if __name__ == "__main__":
    main()
