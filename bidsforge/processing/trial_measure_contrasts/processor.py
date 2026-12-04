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

from .inputs import CELL, identify_trials, read_inputs, recording_groups, source_name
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
    # A sample-quantized timestamp can differ from the original TSV onset by
    # half a sample. Prefer the exact timestamp when the native key agrees.
    exact_onset = local.anchor_onset_s.where(local._onset_precision.eq("exact_time"))
    exact_onset = exact_onset.groupby(local.trial_key).transform("first")
    fs = local._native_fs.where(local._native_fs.gt(0))
    quantized = (local._onset_precision.eq("sample_quantized") &
                 local.anchor_onset_s.sub(local.anchor_sample / fs).abs().le(1e-9) &
                 local.anchor_onset_s.sub(exact_onset).abs().le(0.5 / fs + 1e-9))
    local = local.assign(anchor_onset_s=local.anchor_onset_s.mask(quantized.fillna(False), exact_onset))
    grouped = local.groupby("trial_key", sort=False)
    exact = [col for col in cols[1:] if col != "anchor_onset_s"]
    # Native sample/code identify the trial. Computing its onset via first_samp
    # can introduce sub-nanosecond roundoff between producers.
    onset_range = grouped.anchor_onset_s.max() - grouped.anchor_onset_s.min()
    if grouped[exact].nunique().gt(1).any().any() or onset_range.gt(1e-9).any():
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
        selected = axis.anchor_code.isin(contrast.codes_a + contrast.codes_b)
        known = axis.loc[selected & axis.anchor_sample.notna()]
        if known.duplicated(["anchor_sample", "anchor_code"]).any():
            raise ValueError("Duplicate native anchor in code-based contrast; provide a trial correspondence.")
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
        root = next((p.parent for p in group.primary.path.parents if p.name == "derivatives"), Path("."))
        rows, audits = [], []
        groups_by_contrast = {}
        for contrast in params.contrasts:
            selected = frame.loc[frame.measure_id.isin(contrast.measures) & frame.window_id.isin(contrast.windows)]
            groups = recording_groups(selected, params.level)
            groups_by_contrast[contrast.name] = groups
            selected = selected.assign(group_id=selected.recording_id.map(groups))
            keys = ["recording_id", "trial_key"]
            selected, contrast_trials = identify_trials(selected, contrast, params.level)
            assignments = []
            for recording, trials in contrast_trials.groupby("recording_id", sort=False):
                raw = BIDSFile.from_path(root / recording)
                audit = assign_trials(trials, contrast, BIDSFileGroup(raw, tables))
                audit["recording_id"] = recording
                audit["group_id"] = groups[recording]
                assignments.append(audit)
            audit = pd.concat(assignments, ignore_index=True)
            audits.append(audit)
            selected = selected.merge(audit[keys + ["condition"]], on=keys, validate="many_to_one")
            cells = selected.groupby(["group_id", *CELL], sort=False)
            empty = selected.iloc[:0]
            for group_id, site in selected[["group_id", "site_id"]].drop_duplicates().itertuples(index=False):
                for m in contrast.measures:
                    for w in contrast.windows:
                        key = (group_id, site, m, w)
                        cell = cells.get_group(key) if key in cells.indices else empty
                        rows.append(dict(group_id=group_id, site_id=site, contrast=contrast.name, measure_id=m,
                                         window_id=w, test=params.test, effect_unit=metadata["measure_catalog"][m]["unit"],
                                         **compare_cell(cell, contrast, params)))
        # Preserve the v1 lookup for recordings whose group is common to all their contrasts.
        membership = pd.concat(audits, ignore_index=True)
        pairs = membership[["recording_id", "group_id"]].drop_duplicates()
        common = pairs.loc[~pairs.recording_id.duplicated(keep=False)].set_index("recording_id")
        metadata.update(schema_name="trial_measure_contrasts", schema_version=1, scipy_version=scipy.__version__,
                        parameters=params.model_dump(mode="json"), recording_groups=common.group_id.to_dict(),
                        recording_groups_by_contrast=groups_by_contrast,
                        resolver_tables=[source_name(f.path) for f in tables], resolver_matching="unique_onset",
                        row_key=["group_id", "site_id", "contrast", "measure_id", "window_id"])
        contrasts = correct_families(pd.DataFrame(rows), params)
        if params.level == "recording":
            contrasts["recording_id"] = contrasts.group_id
        return TrialMeasureContrastsResult(
            source_group=group, metadata=metadata, contrasts=contrasts,
            audit=membership.rename(columns={"trial_key": "trial_id"}),
        )
