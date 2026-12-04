"""Construct one annotation per electrical site and method definition."""
from pathlib import Path

import numpy as np
import pandas as pd

from .annotation import annotate
from .audit import concordance
from .result import SiteAnnotations
from .sources import AnnotationMethod, load_source


def _reconcile(previous, current):
    """Allow missing evidence in one run, reject incompatible observed evidence."""
    def located(row):
        return np.isfinite(row["x_mm"])

    a, b = previous, current
    if located(a) and located(b):
        fields = ["coordinate_frame", "anchor_contact"]
        xyz = ["x_mm", "y_mm", "z_mm"]
        if (any(a[k] != b[k] for k in fields)
                or not np.allclose([a[k] for k in xyz], [b[k] for k in xyz], atol=1e-9, rtol=0)):
            raise ValueError(f"Conflicting coordinates across recordings for {a['site_id']}")
    if a["atlas_label"] and b["atlas_label"]:
        if any(a[k] != b[k] for k in ("atlas_label", "label_contact", "atlas_score")):
            raise ValueError(f"Conflicting labels across recordings for {a['site_id']}")
    for best, other in ((a, b), (b, a)):
        if (located(best) or not located(other)) and (best["atlas_label"] or not other["atlas_label"]):
            if other["selected"] and not best["selected"]:
                continue
            return best
    raise ValueError(f"Partial evidence across recordings requires explicit resolution for {a['site_id']}")


def annotate_sites(bids_root, inventory, methods, *, threshold_mm=1e-6):
    """Annotate raw or derivative inventory rows, independently of scientific measures."""
    root = Path(bids_root).resolve()
    methods = [AnnotationMethod.model_validate(m) for m in methods]
    keys = [(m.method_id, m.version, m.space) for m in methods]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Supply unique method, version and space combinations.")
    if inventory.empty:
        raise ValueError("The channel inventory is empty.")
    inventory = inventory.drop_duplicates().reset_index(drop=True)
    grain = ["source_file", "recording_id", "montage", "channel_name"]
    if inventory.duplicated(grain).any():
        raise ValueError("Conflicting channel mappings in the same source.")
    rows, sources, table_cache, atlas_cache = {}, [], {}, {}
    for (recording, subject, implant), channels in inventory.groupby(
            ["recording_id", "subject", "implantation_id"], sort=False, dropna=False):
        if Path(recording).is_absolute() or ".." in Path(recording).parts:
            raise ValueError(f"Expected a relative recording path: {recording}")
        for method in methods:
            def source(spec):
                return load_source(root, recording, subject, implant, method.space, spec, table_cache)

            geom = source(method.table)
            labels = None
            if method.label_source != "atlas":
                labels = source(method.label_table) if method.label_table else geom
            sources.append(dict(recording_id=recording, method_id=method.method_id, version=method.version,
                                space=method.space, coordinates=geom.path, label_table=labels.path if labels else "",
                                coordsystem=geom.sidecar, unit=geom.unit, frame=geom.frame,
                                frame_description=geom.description))
            for site in channels.drop_duplicates("site_id").itertuples():
                row = annotate(site, method, geom, labels, atlas_cache)
                key = (method.method_id, method.version, method.space, site.site_id)
                rows[key] = _reconcile(rows[key], row) if key in rows else row
    annotations = pd.DataFrame(rows.values())
    detail, counts = concordance(annotations, threshold_mm)
    provenance = dict(schema_name="site_annotations", schema_version=1, threshold_mm=threshold_mm,
                      bipolar_coordinate_priority=["explicit_bipole", "midpoint"],
                      methods=[m.model_dump(mode="json") for m in methods], sources=sources)
    return SiteAnnotations(inventory, annotations, detail, counts, provenance)
