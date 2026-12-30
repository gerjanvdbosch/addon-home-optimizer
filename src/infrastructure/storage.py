import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from pydantic import BaseModel

from domain.jobs import JsonType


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


class JsonStorage:
    def __init__(self, path: str | Path, format: bool = False):
        self.path = Path(path)
        self.format = format

    def save(self, obj: JsonType | BaseModel | pd.DataFrame) -> None:
        if isinstance(obj, BaseModel):
            obj = obj.model_dump(mode="json")

        if isinstance(obj, pd.DataFrame):
            obj = obj.reset_index().to_dict(orient="records")

        with replacing(self.path) as file:
            file.write(
                json.dumps(
                    obj,
                    default=str,
                    indent=2 if self.format else None,
                ).encode()
            )

    def load(self) -> JsonType:
        if not self.path.exists():
            return {}

        return json.loads(
            self.path.read_text(
                encoding="utf-8",
            )
        )
