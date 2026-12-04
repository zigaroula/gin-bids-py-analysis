from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.base import BaseProcessing, BaseProcessingResult
from bidsforge.processing.utils.events import AnnotationEvent
from bidsforge.processing.utils.tables import is_supported_table

from .inputs import CELL, identify_trials, read_inputs, source_name
from .params import TrialMeasureContrastsParams
from .stats import compare_cell, correct_families


@dataclass(kw_only=True)
class TrialMeasureContrastsResult(BaseProcessingResult):
    contrasts: pd.DataFrame
    audit: pd.DataFrame


def _trial_axis(local, contrast):
    cols = ["trial_key", "anchor_sample", "anchor_code", "anchor_onset_s"]
    if contrast.label_column and contrast.label_column not in cols:
        cols.append(contrast.label_column)
    grouped = local.groupby("trial_key", sort=False)
    if grouped[cols[1:]].nunique().gt(1).any().any():
        raise ValueError("Producer anchors or stored labels disagree for the same trial.")
    axis = grouped[cols[1:]].first().reset_index()
    if contrast.label_column:
        axis["stored_label"] = axis[contrast.label_column]
    origins = {k: json.dumps(dict(zip(rows.source, rows.trial_id)), ensure_ascii=False)
               for k, rows in grouped}
    axis["source_trials"] = axis.trial_key.map(origins)
    return axis


def assign_trials(local, contrast, raw_group):
    axis = _trial_axis(local, contrast)
    axis["condition"] = pd.Series(None, index=axis.index, dtype="object")
    axis["exclusion_reason"] = "outside_contrast"
    if contrast.resolver:
        axis["exclusion_reason"] = "missing_native_anchor"
        keys = ["anchor_sample", "anchor_code"]
        complete = axis.anchor_sample.notna() & axis.anchor_code.ne("") & np.isfinite(axis.anchor_onset_s)
        ambiguous = axis.duplicated(keys, keep=False) & complete
        axis.loc[ambiguous, "exclusion_reason"] = "ambiguous_native_anchor"
        candidates = axis.loc[complete & ~ambiguous].sort_values("anchor_sample")
        events = [AnnotationEvent(row.anchor_onset_s, 0., "Stimulus", row.anchor_code, row.anchor_code)
                  for row in candidates.itertuples()]
        resolved = contrast.resolver.resolve_trials(raw_group, raw_group.primary, events)
        for index, trial in zip(candidates.index, resolved, strict=True):
            if not trial.keep:
                axis.at[index, "exclusion_reason"] = trial.exclusion_reason or "resolver_excluded"
            elif trial.label in (contrast.condition_a, contrast.condition_b):
                axis.at[index, "condition"] = trial.label
            else:
                axis.at[index, "exclusion_reason"] = "outside_contrast"
    elif contrast.label_column:
        labels = axis["stored_label"]
        accepted = labels.isin([contrast.condition_a, contrast.condition_b])
        axis.loc[accepted, "condition"] = labels[accepted]
        axis.loc[labels.isna() | labels.eq(""), "exclusion_reason"] = "missing_label"
    else:
        axis.loc[axis.anchor_code.isin(contrast.codes_a), "condition"] = contrast.condition_a
        axis.loc[axis.anchor_code.isin(contrast.codes_b), "condition"] = contrast.condition_b
        axis.loc[axis.anchor_code.eq(""), "exclusion_reason"] = "missing_anchor_code"
    axis.loc[axis.condition.notna(), "exclusion_reason"] = None
    axis["contrast"] = contrast.name
    return axis


class TrialMeasureContrastsProcessing(BaseProcessing):
    """Each BIDSFileGroup is one analysis: scalar HDF5 sources plus optional resolver tables."""

    def __init__(self, params: TrialMeasureContrastsParams):
        self.params = params

    def process_group(self, group: BIDSFileGroup, progress_tracking_position=0):
        params = self.params
        tables = [f for f in group.secondaries if is_supported_table(f)]
        files = [f for f in group.all_files if f not in tables]
        frame, metadata = read_inputs(files, params)
        frame, local, groups = identify_trials(frame, params)
        root = next((p.parent for p in group.primary.path.parents if p.name == "derivatives"), Path("."))
        rows, audits = [], []
        for contrast in params.contrasts:
            selected = frame.loc[frame.measure_id.isin(contrast.measures) & frame.window_id.isin(contrast.windows)]
            assignments = []
            for recording, trials in local.groupby("recording_id", sort=False):
                raw = BIDSFile.from_path(root / recording)
                audit = assign_trials(trials, contrast, BIDSFileGroup(raw, tables))
                audit["recording_id"] = recording
                audit["group_id"] = groups[recording]
                assignments.append(audit)
            audit = pd.concat(assignments, ignore_index=True)
            audits.append(audit)
            keys = ["recording_id", "trial_key"]
            selected = selected.merge(audit[keys + ["condition"]], on=keys, validate="many_to_one")
            cells = selected.groupby(["group_id", *CELL], sort=False)
            empty = selected.iloc[:0]
            for group_id, site in frame[["group_id", "site_id"]].drop_duplicates().itertuples(index=False):
                for m in contrast.measures:
                    for w in contrast.windows:
                        key = (group_id, site, m, w)
                        cell = cells.get_group(key) if key in cells.indices else empty
                        rows.append(dict(group_id=group_id, site_id=site, contrast=contrast.name, measure_id=m,
                                         window_id=w, test=params.test, effect_unit=metadata["measure_catalog"][m]["unit"],
                                         **compare_cell(cell, contrast, params)))
        metadata.update(schema_name="trial_measure_contrasts", schema_version=1, scipy_version=scipy.__version__,
                        parameters=params.model_dump(mode="json"), recording_groups=groups,
                        resolver_tables=[source_name(f.path) for f in tables], resolver_matching="unique_onset",
                        row_key=["group_id", "site_id", "contrast", "measure_id", "window_id"])
        return TrialMeasureContrastsResult(
            source_group=group, metadata=metadata, contrasts=correct_families(pd.DataFrame(rows), params),
            audit=pd.concat(audits, ignore_index=True).rename(columns={"trial_key": "trial_id"}),
        )
