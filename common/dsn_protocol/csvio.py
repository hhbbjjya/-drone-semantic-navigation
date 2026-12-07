"""CSV logs whose columns come from the protocol models (PROTOCOL.md section 9).

Column names and order = the model's field order. Opening an existing file whose
header differs raises an error, so schema drift between versions is caught
instead of silently mixing columns.

Encoding rules: None -> empty cell; bool -> "true"/"false"; enums -> their value.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Generic, Type, TypeVar, Union

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def columns(model_cls: Type[BaseModel]) -> list[str]:
    return list(model_cls.model_fields)


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list, tuple)):
        raise TypeError("CSV records must be flat (no dict/list/tuple fields)")
    return str(v)


def to_row(record: BaseModel) -> list[str]:
    d = record.model_dump(mode="json")
    return [_cell(d[c]) for c in columns(type(record))]


class CsvLog(Generic[M]):
    """Append-only CSV log for one record type."""

    def __init__(self, path: Union[str, Path], model_cls: Type[M]):
        self.path = Path(path)
        self.model_cls = model_cls
        self.cols = columns(model_cls)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != self.cols:
                raise ValueError(
                    f"{self.path}: existing header {header} does not match {model_cls.__name__} columns {self.cols}"
                )
        else:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.cols)

    def append(self, record: M) -> None:
        if not isinstance(record, self.model_cls):
            raise TypeError(f"expected {self.model_cls.__name__}, got {type(record).__name__}")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(to_row(record))


def read_csv(path: Union[str, Path], model_cls: Type[M]) -> list[M]:
    """Read and validate every row. Empty cells fall back to the field default."""
    out: list[M] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns(model_cls):
            raise ValueError(f"{path}: header {reader.fieldnames} != {model_cls.__name__} columns")
        for row in reader:
            out.append(model_cls.model_validate({k: v for k, v in row.items() if v != ""}))
    return out
