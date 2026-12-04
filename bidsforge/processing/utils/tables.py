"""Reusable helpers for BIDS TSV/CSV table loading and cell coercion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from bidsforge.bids.file import BIDSFile

_TABLE_DELIMITERS: dict[str, str] = {
    ".tsv": "\t",
    ".csv": ",",
}


@dataclass(frozen=True)
class LoadedTableRow:
    values: dict[str, str]
    file: BIDSFile
    row_index: int


def is_supported_table(file: BIDSFile) -> bool:
    return file.extension in _TABLE_DELIMITERS


def load_table_rows(files: Sequence[BIDSFile]) -> list[LoadedTableRow]:
    rows: list[LoadedTableRow] = []
    for file in files:
        if not is_supported_table(file):
            continue
        with file.ensure_loaded() as row_dicts:
            for idx, values in enumerate(row_dicts):
                rows.append(LoadedTableRow(values=values, file=file, row_index=idx))
    return rows


def row_value(row: LoadedTableRow | None, column: str | None) -> str | None:
    if row is None or column is None:
        return None
    return row.values.get(column)


def optional_table_value(row: LoadedTableRow | None, column: str | None) -> str | None:
    """Read an identifier or numeric field, treating the BIDS missing marker as absent."""
    value = row_value(row, column)
    if value is None:
        return None
    text = str(value).strip()
    return None if text.casefold() in {"", "n/a", "nan"} else text


def row_float_value(row: LoadedTableRow | None, column: str | None) -> float | None:
    raw_value = optional_table_value(row, column)
    if raw_value is None:
        return None
    return float(raw_value)


def row_int_value(row: LoadedTableRow | None, column: str | None) -> int | None:
    raw_value = optional_table_value(row, column)
    if raw_value is None:
        return None
    return int(raw_value)

def row_code_value(row: LoadedTableRow | None, column: str | None) -> str | None:
    raw_value = row_value(row, column)
    if raw_value is None or raw_value == "":
        return None
    return str(int(raw_value)) if raw_value.isdigit() else raw_value

def select_column(columns: Sequence[str], preferred: Sequence[str]) -> str | None:
    by_norm = {column.casefold(): column for column in columns}
    for wanted in preferred:
        match = by_norm.get(wanted.casefold())
        if match is not None:
            return match
    return None

