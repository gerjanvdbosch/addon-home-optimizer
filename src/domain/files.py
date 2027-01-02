import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


@contextmanager
def replacing(path: Path) -> Iterator[BinaryIO]:
    """A file to write that takes the place of `path` once it is on the disk:
    cut off by a power failure or a killed job, `path` is still the old one
    whole."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")

    with temporary.open("wb") as file:
        yield file
        file.flush()
        os.fsync(file.fileno())

    temporary.replace(path)
