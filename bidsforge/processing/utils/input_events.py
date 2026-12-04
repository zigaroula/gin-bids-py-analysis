"""Resolve event inputs for processors that consume continuous recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.bids.matching import recording_table_matches


EventSource = Literal["annotations", "events_tsv", "auto"]
ResolvedEventSource = Literal["annotations", "events_tsv"]
EventOnsetPrecision = Literal["sample_quantized", "exact_time"]


@dataclass(frozen=True)
class ResolvedInputEvents:
    """Events selected for a continuous-recording processor."""

    events: Any
    source_requested: EventSource
    source_resolved: ResolvedEventSource
    onset_precision: EventOnsetPrecision
    event_file: Path | None = None

    def metadata(self) -> dict[str, str | None]:
        """Return a JSON/HDF5-friendly metadata snapshot."""
        return {
            "events_source_requested": self.source_requested,
            "events_source_resolved": self.source_resolved,
            "events_onset_precision": self.onset_precision,
            "events_file": str(self.event_file) if self.event_file is not None else None,
        }


def resolve_input_events(
    group: BIDSFileGroup,
    raw: Any,
    source: EventSource,
    *,
    primary_file: BIDSFile | None = None,
    measured_only: bool = False,
) -> ResolvedInputEvents:
    """Resolve processor input events from annotations or a secondary TSV.

    ``events_tsv`` intentionally inspects only ``group.secondaries``. This keeps
    grouping explicit and avoids processors silently discovering files on disk.
    """
    if source not in {"annotations", "events_tsv", "auto"}:
        raise ValueError(
            "events_source must be one of 'annotations', 'events_tsv', or 'auto'."
        )

    primary = primary_file or group.primary
    if source == "annotations":
        return ResolvedInputEvents(
            events=raw.annotations,
            source_requested=source,
            source_resolved="annotations",
            onset_precision="sample_quantized",
            event_file=None,
        )

    events_file = _matching_events_tsv(group, primary)

    if source == "events_tsv" and events_file is None:
        raise FileNotFoundError(
            f"events_source='events_tsv' requested for {primary.path.name!r}, "
            "but no matching _events.tsv was found in group.secondaries."
        )

    if source == "events_tsv" or (source == "auto" and events_file is not None):
        assert events_file is not None
        return ResolvedInputEvents(
            events=_load_events_tsv_as_annotations(events_file, measured_only=measured_only),
            source_requested=source,
            source_resolved="events_tsv",
            onset_precision="exact_time",
            event_file=events_file.path,
        )

    # source == "auto" and no compatible events TSV was found.
    return ResolvedInputEvents(
        events=raw.annotations,
        source_requested=source,
        source_resolved="annotations",
        onset_precision="sample_quantized",
        event_file=None,
    )


def _matching_events_tsv(
    group: BIDSFileGroup,
    primary_file: BIDSFile,
) -> BIDSFile | None:
    candidates = [
        file
        for file in group.secondaries
        if file.suffix == "events"
        and str(file.extension or "").lower() == ".tsv"
        and recording_table_matches(primary_file.entities, file.entities)
    ]

    if not candidates:
        return None
    if len(candidates) > 1:
        names = ", ".join(sorted(file.path.name for file in candidates))
        raise ValueError(
            f"Ambiguous _events.tsv secondary for {primary_file.path.name!r}: {names}."
        )
    return candidates[0]


def _load_events_tsv_as_annotations(
    events_file: BIDSFile, *, measured_only: bool = False,
) -> list[dict[str, Any]]:
    with events_file.ensure_loaded() as rows:
        return [
            _events_tsv_row_to_annotation(row, events_file)
            for row in rows
            if not measured_only or _event_is_measured(row)
        ]


def _event_is_measured(row: Mapping[str, Any]) -> bool:
    if "programmatic" not in row and "on_measured_signal" not in row:
        return True
    return (
        str(row.get("programmatic", "")).strip().lower() == "false"
        or str(row.get("on_measured_signal", "")).strip() in {"1", "1.0"}
    )


def _events_tsv_row_to_annotation(
    row: Mapping[str, Any],
    events_file: BIDSFile,
) -> dict[str, Any]:
    onset_text = _clean_value(row.get("onset"))
    if onset_text is None:
        raise ValueError(f"Missing required 'onset' column in {events_file.path.name!r}.")

    duration_text = _clean_value(row.get("duration")) or "0"
    code = _clean_value(row.get("code"))
    event_type = _event_type_from_row(row)

    if code is not None:
        description = f"{event_type}/S {code}"
    else:
        label = (
            _clean_value(row.get("description"))
            or _clean_value(row.get("trial_type"))
            or "n/a"
        )
        description = label if "/" in label else f"{event_type}/{label}"

    return {
        "onset": float(onset_text),
        "duration": float(duration_text),
        "description": description,
        **({"sample": row["sample"]} if _clean_value(row.get("sample")) is not None else {}),
    }


def _event_type_from_row(row: Mapping[str, Any]) -> str:
    raw_event_type = _clean_value(row.get("event_type"))
    if raw_event_type in {"Stimulus", "Response", "Comment"}:
        return raw_event_type

    trial_type = _clean_value(row.get("trial_type"))
    if trial_type in {"Stimulus", "Response", "Comment"}:
        return trial_type

    return "Stimulus"


def _clean_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"n/a", "nan", "none"}:
        return None
    return text
