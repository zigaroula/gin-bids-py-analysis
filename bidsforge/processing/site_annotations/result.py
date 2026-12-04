"""Persist, select and join the anatomical derivative without changing scientific rows."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bidsforge import __version__
from bidsforge.processing.utils.channels import normalize_channel_name

TABLES = ("channel_sites", "annotations", "concordance", "counts")


@dataclass
class SiteAnnotations:
    channel_sites: pd.DataFrame
    annotations: pd.DataFrame
    concordance: pd.DataFrame
    counts: pd.DataFrame
    provenance: dict

    def write(self, bids_root):
        """Publish a complete immutable set of tables with one atomic manifest update."""
        folder = Path(bids_root) / "derivatives" / "site_annotations"
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            staging = Path(temp) / "tables"
            staging.mkdir()
            digest = hashlib.sha256()
            for name in TABLES:
                path = staging / f"{name}.tsv"
                getattr(self, name).to_csv(path, sep="\t", index=False, lineterminator="\n", encoding="utf-8")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            snapshot = folder / digest.hexdigest()
            try:
                staging.rename(snapshot)
            except OSError:
                if not snapshot.is_dir():
                    raise
            manifest = dict(self.provenance, tables={name: f"{snapshot.name}/{name}.tsv" for name in TABLES})
            description = dict(Name="Anatomical site annotations", BIDSVersion="1.11.1", DatasetType="derivative",
                               GeneratedBy=[dict(Name="BIDSForge", Version=__version__)])
            description_path = Path(temp) / "dataset_description.json"
            description_path.write_text(json.dumps(description, indent=2), encoding="utf-8")
            description_path.replace(folder / description_path.name)
            manifest_path = Path(temp) / "provenance.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest_path.replace(folder / "provenance.json")
        return folder

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        manifest = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
        if (manifest.get("schema_name"), manifest.get("schema_version")) != ("site_annotations", 1):
            raise ValueError("Unsupported site_annotations schema.")
        frames = {}
        for name, path in manifest.pop("tables").items():
            frame = pd.read_csv(folder / path, sep="\t", dtype=str, keep_default_na=False, float_precision="round_trip")
            for column in frame:
                if column in {"x_mm", "y_mm", "z_mm", "distance_mm", "atlas_score"} or column.startswith("n_"):
                    frame[column] = pd.to_numeric(frame[column])
                elif column in {"selected", "selected_a", "selected_b", "selection_disagreement",
                                "region_agreement", "position_disagreement"}:
                    frame[column] = frame[column].replace("", pd.NA).map({"True": True, "False": False}).astype("boolean")
            frames[name] = frame
        return cls(**frames, provenance=manifest)

    def select(self, method_id, version, space):
        rows = self.annotations
        rows = rows.loc[rows.method_id.eq(method_id) & rows.version.eq(version) & rows.space.eq(space)]
        if rows.empty or rows.site_id.duplicated().any():
            raise ValueError("Expected one annotation per site for this method, version and space.")
        return rows

    def join(self, measurements, *, method_id, version, space):
        """Left many-to-one join. Keep source columns, row order, index and ambiguous measurements."""
        selected = self.select(method_id, version, space)
        selected = selected.loc[selected.status.ne("ambiguous_identity")].set_index("site_id").add_prefix("annotation_")
        mapping = self.channel_sites.loc[self.channel_sites.identity_status.eq("resolved"),
                                         ["recording_id", "source_site_id", "site_id"]].drop_duplicates()
        recording = measurements.get("recording_id")
        if recording is None and "group_id" in measurements:
            # Earlier recording-level contrast TSVs only stored the relative
            # BIDS recording path in group_id. Pooled group IDs are JSON arrays.
            groups = measurements.group_id
            if groups.astype("string").str.match(r"^sub-[^/]+/", na=False).all():
                recording = groups
        if recording is not None:
            scope = ["recording_id", "source_site_id"]
            lookup = pd.MultiIndex.from_arrays([recording, measurements.site_id], names=scope)
        else:
            scope = ["source_site_id"]
            lookup = measurements.site_id
        mapping = mapping[scope + ["site_id"]].drop_duplicates().set_index(scope)
        mapping = mapping.loc[mapping.index.isin(lookup)]
        if not mapping.index.is_unique:
            raise ValueError("Source site has conflicting anatomical identities in the requested scope.")
        keys = pd.Series(mapping.site_id.reindex(lookup).to_numpy(), index=measurements.index).fillna(measurements.site_id)
        selected.insert(0, "annotation_site_id", selected.index)
        if set(selected) & set(measurements):
            raise ValueError("Annotation columns already exist in scientific table.")
        annotations = selected.reindex(keys)
        annotations.index = measurements.index
        joined = pd.concat([measurements, annotations], axis=1)
        joined.attrs = measurements.attrs.copy()
        return joined

    def manual_region_channels(self, *, method_id, version, space, source_files=None):
        """Resolve subject/channel labels within the exact derivatives entering a manual ROI group."""
        axis = self.channel_sites
        if source_files is not None:
            requested = set(source_files)
            if missing := requested - set(axis.source_file):
                raise ValueError(f"Unknown ROI source files: {sorted(missing)}")
            axis = axis.loc[axis.source_file.isin(requested)]
        axis = axis.assign(normalized=axis.channel_name.map(normalize_channel_name))
        rows = self.select(method_id, version, space)
        selected = axis.merge(rows.loc[rows.selected, ["site_id", "region"]], on="site_id", validate="many_to_one")
        keys = ["subject", "normalized"]
        ambiguous = axis.groupby(keys).site_id.nunique().gt(1)
        for key in selected[keys].itertuples(index=False, name=None):
            if ambiguous[key]:
                raise ValueError(f"Ambiguous ROI channel {key}: narrow the derivative group.")
        output = {}
        for (region, subject), group in selected.drop_duplicates(keys).groupby(["region", "subject"]):
            output.setdefault(region, {})[subject] = group.channel_name.tolist()
        return output
