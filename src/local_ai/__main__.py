"""Module entrypoint for ``python -m local_ai``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
