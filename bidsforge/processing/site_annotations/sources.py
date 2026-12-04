"""Scoped BIDS and external localization tables."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bidsforge.bids.helpers import parse_entities, normalize_subject_value
from bidsforge.bids.matching import recording_table_matches
from bidsforge.processing.utils.channels import normalize_channel_name

MISSING = {"", "n/a", "na", "none", "nan", "unknown", "not available"}
ROLES = {"subject", "implantation_id", "name", "reference", "x", "y", "z", "label",
         "bipolar_x", "bipolar_y", "bipolar_z", "bipolar_label"}


class TableSource(BaseModel):
    """Columns maps canonical roles to exact source headers."""
    model_config = ConfigDict(extra="forbid")
    path: Path | None = None
    columns: dict[str, str] = Field(default_factory=dict)
    unit: str = ""
    frame: str = ""
    atlas_identifier: str = ""
    atlas_version: str = ""
    name_matching: Literal["casefold", "exact"] = "casefold"

    @model_validator(mode="after")
    def check_roles(self):
        if self.columns.keys() - ROLES:
            raise ValueError(f"Unknown column roles: {self.columns.keys() - ROLES}")
        if self.path and "subject" not in self.columns:
            raise ValueError("An external table needs a subject column.")
        if not self.path and (self.frame or self.unit):
            raise ValueError("BIDS frame and units come from coordsystem.json.")
        return self


class StatisticalAtlas(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    identifier: str = Field(min_length=1)
    version: str = Field(min_length=1)
    space: str = Field(min_length=1)
    coordinate_frame: str | None = Field(default=None, min_length=1)


class AnnotationMethod(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    method_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    space: str  # BIDS space entity, empty for an unqualified electrodes table
    table: TableSource = Field(default_factory=TableSource)
    label_table: TableSource | None = None
    location: Literal["bipole", "positive", "negative"] = "bipole"
    label_rule: Literal["point", "positive", "negative", "mixed"] = "point"
    label_source: Literal["imported", "atlas", "imported_then_atlas"] = "imported_then_atlas"
    atlas: StatisticalAtlas | None = None
    regions: dict[str, str]
    selected_regions: list[str]
    mixed_inside_regions: list[str] | None = None
    require_coordinates: bool = False

    @model_validator(mode="after")
    def check_rules(self):
        if self.label_source == "atlas" and self.atlas is None:
            raise ValueError("label_source='atlas' requires a statistical atlas.")
        if self.label_rule == "mixed" and self.location != "bipole":
            raise ValueError("Mixed contact selection requires a bipolar base location.")
        if any(not label.strip() or not region.strip() for label, region in self.regions.items()):
            raise ValueError("Labels and regions must be nonempty.")
        if self.mixed_inside_regions is not None and self.label_rule != "mixed":
            raise ValueError("mixed_inside_regions applies to the mixed contact rule.")
        if set(self.selected_regions + (self.mixed_inside_regions or [])) - set(self.regions.values()):
            raise ValueError("Selected regions must occur in the label dictionary.")
        return self


@dataclass
class SourceRows:
    rows: dict
    aliases: dict
    path: str
    frame: str
    unit: str
    description: str
    sidecar: str
    name_matching: str

    def row(self, contact):
        if contact in self.rows:
            return self.rows[contact]
        name = self.aliases.get(normalize_channel_name(contact), "")
        return self.rows.get(name, {})

    def same_contact(self, first, second):
        if self.name_matching == "exact":
            return first == second
        return normalize_channel_name(first) == normalize_channel_name(second)


def inherited_table(root, recording, space, suffix, extensions):
    """Find the most specific compatible file at the nearest BIDS directory level."""
    target = root / recording
    entities = parse_entities(target)
    for folder in target.parents:
        candidates = []
        for path in folder.glob(f"*{suffix}.*"):
            if path.stem.split("_")[-1] != suffix:
                continue
            fields = parse_entities(path)
            file_space = fields.pop("space", "")
            if (path.is_file() and path.suffix.lower() in extensions and file_space == space
                    and recording_table_matches(entities, fields, alias_groups=[(k,) for k in fields])):
                candidates.append((len(fields), path))
        if candidates:
            specificity = max(score for score, _ in candidates)
            best = [path for score, path in candidates if score == specificity]
            if len(best) != 1:
                raise ValueError(f"Ambiguous {suffix} match for {target.name}: {best}")
            return best[0]
        if folder == root:
            break
    return None


def _table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else csv.Sniffer().sniff(
            stream.readline(), delimiters=",;\t").delimiter
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter)
        header = reader.fieldnames or []
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate columns in {path}")
        return header, list(reader)


def load_source(root, recording, subject, implant, space, spec, cache):
    sidecar = None
    frame, unit, description = spec.frame, spec.unit, ""
    if spec.path:
        path = (root / spec.path).resolve()
    else:
        path = inherited_table(root, recording, space, "electrodes", {".tsv", ".csv"})
        if path:
            sidecar = inherited_table(root, recording, space, "coordsystem", {".json"})
        if sidecar:
            meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            frame = str(meta.get("iEEGCoordinateSystem") or "")
            unit = str(meta.get("iEEGCoordinateUnits") or "")
            description = str(meta.get("iEEGCoordinateSystemDescription") or "")
    relative = lambda p: p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
    rows, aliases = {}, {}
    if path:
        if path not in cache:
            cache[path] = _table(path)
        headers, records = cache[path]
        columns = {role: role for role in ROLES if role in headers}
        columns["name"] = "name"
        if "bipolar_reference" in headers:
            columns["reference"] = "bipolar_reference"
        columns.update(spec.columns)
        if missing := set(columns.values()) - set(headers):
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        if spec.path and implant and "implantation_id" not in spec.columns:
            raise ValueError(f"External table requires an implantation_id column for {implant!r}.")
        for record in records:
            row = {role: (record[col] or "").strip() for role, col in columns.items()}
            if "subject" in row and normalize_subject_value(row["subject"]) != subject:
                continue
            if "implantation_id" in row and row["implantation_id"] != implant:
                continue
            name = row["name"]
            if not name:
                continue
            if name in rows and rows[name] != row:
                raise ValueError(f"Conflicting rows for contact {name!r} in {path}")
            norm = normalize_channel_name(name)
            if spec.name_matching == "casefold" and aliases.setdefault(norm, name) != name:
                raise ValueError(f"Conflicting rows after normalizing {name!r} in {path}")
            rows[name] = row
    return SourceRows(rows, aliases, relative(path) if path else "", frame, unit, description,
                      relative(sidecar) if sidecar else "", spec.name_matching)
