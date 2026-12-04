"""Read v1 scalar tables, compare physical definitions and establish observation identities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bidsforge.bids.helpers import parse_entities
from bidsforge.processing.tfr_band_measures import load_trial_measures
from bidsforge.processing.tfr_band_measures.identity import anchor_key_status


LOCAL_TRIAL = ["source", "recording_id", "trial_id"]
CELL = ["site_id", "measure_id", "window_id"]
ESTIMATOR_SETTINGS = (
    "time_frequency_method", "transform_scope", "morlet_n_cycles", "spectral_settings",
    "computation_frequency_hz", "time_decimation", "event_sample_shift_samples",
    "fieldtrip_rounding", "fieldtrip_polyorder", "fieldtrip_pad_s", "fieldtrip_padtype",
    "fieldtrip_scaling", "montage_mode", "bipolar_direction",
)


def source_name(path):
    path = Path(path)
    parts = path.parts
    if "derivatives" in parts:
        return Path(*parts[parts.index("derivatives"):]).as_posix()
    subject = "sub-" + parse_entities(path).get("sub", "")
    if subject in parts[:-1]:
        return Path(*parts[parts.index(subject):]).as_posix()
    return path.resolve().as_posix()


def _encoded_site_is_resolved(site):
    """Recognize the v1 electrical-site key when a producer omits identity_status."""
    try:
        key = json.loads(site)
    except (ValueError, TypeError):
        return False
    if not isinstance(key, list) or len(key) < 3 or not key[0]:
        return False
    return ((key[2] == "mono" and len(key) == 4 and bool(key[3]))
            or (key[2] == "bipolar" and len(key) == 5 and all(key[3:]) and key[3] != key[4]))


def _different_fields(left, right, prefix=""):
    for k in sorted(left.keys() | right.keys()):
        name = prefix + k
        a, b = left.get(k), right.get(k)
        if isinstance(a, dict) or isinstance(b, dict):
            if a != b:
                yield from _different_fields(a if isinstance(a, dict) else {},
                                             b if isinstance(b, dict) else {}, name + ".")
                yield name
        elif k not in left or k not in right or a != b:
            yield name


def _register(catalog, key, definition):
    if key in catalog and catalog[key] != definition:
        differences = ", ".join(_different_fields(catalog[key], definition))
        raise ValueError(f"Incompatible {key!r}: {differences}.")
    catalog[key] = definition


def _read_map(path, keys, values):
    mapping = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if missing := set(keys + values) - set(mapping):
        raise ValueError(f"Missing correspondence columns: {sorted(missing)}.")
    if mapping.duplicated(keys).any() or mapping[keys + values].eq("").any().any():
        raise ValueError(f"Correspondence requires unique keys and nonempty values in {path}.")
    return mapping


def _apply_trial_map(frame, path):
    mapping = _read_map(path, LOCAL_TRIAL, ["anchor_sample", "anchor_code"])
    fields = ["anchor_sample", "anchor_code"]
    if "anchor_onset_s" in mapping:
        fields.append("anchor_onset_s")
        mapping["anchor_onset_s"] = pd.to_numeric(mapping.anchor_onset_s)
    mapping["anchor_sample"] = mapping.anchor_sample.astype("Int64")
    if (mapping.anchor_sample < 0).any():
        raise ValueError("Mapped native samples must be nonnegative.")
    native = frame[LOCAL_TRIAL + ["anchor_sample", "anchor_code"]].drop_duplicates()
    duplicates = native.duplicated(["source", "recording_id", "anchor_sample", "anchor_code"], keep=False)
    ambiguous = native.loc[duplicates & native.anchor_sample.notna() & native.anchor_code.ne(""), LOCAL_TRIAL]
    frame = frame.merge(mapping[LOCAL_TRIAL + fields], on=LOCAL_TRIAL, how="left",
                        suffixes=("", "_mapped"), validate="many_to_one")
    remappable = pd.MultiIndex.from_frame(frame[LOCAL_TRIAL]).isin(pd.MultiIndex.from_frame(ambiguous))
    changed_sample = frame.anchor_sample_mapped.notna() & frame.anchor_sample.ne(frame.anchor_sample_mapped)
    frame.loc[remappable & changed_sample, "anchor_onset_s"] = np.nan
    for field in fields:
        original = frame[field].replace("", pd.NA) if field == "anchor_code" else frame[field]
        mapped = frame.pop(field + "_mapped")
        if (~remappable & mapped.notna() & original.notna() & original.ne(mapped)).any():
            raise ValueError(f"Trial correspondence conflicts with stored {field}.")
        frame[field] = mapped.combine_first(original)
    return frame


def read_inputs(files, params):
    measures, windows, supports, sources, frames = {}, {}, {}, {}, []
    selected = {(m, w) for c in params.contrasts for m in c.measures for w in c.windows}
    for file in files:
        name = source_name(file.path)
        if name in sources:
            raise ValueError(f"Duplicate measure source {name}.")
        frame = load_trial_measures(file.path)
        meta = frame.attrs
        frame.attrs = {}
        settings = meta.get("source_settings", {})
        estimator = {k: settings[k] for k in ESTIMATOR_SETTINGS if k in settings}
        if isinstance(estimator.get("spectral_settings"), str):
            estimator["spectral_settings"] = json.loads(estimator["spectral_settings"])
        if "native_sampling_frequency_hz" in meta:
            estimator["native_sampling_frequency_hz"] = meta["native_sampling_frequency_hz"]
        mc, wc = meta.get("measure_catalog", {}), meta.get("window_catalog", {})
        sources[name] = {k: meta[k] for k in ("source_tfr", "recording_id", "anchor_key_status") if k in meta}
        mask = pd.MultiIndex.from_frame(frame[["measure_id", "window_id"]]).isin(selected)
        frame = frame.loc[mask].copy()
        if frame.empty:
            continue
        for key in ["recording_id", "trial_id", *CELL]:
            if frame[key].isna().any() or frame[key].eq("").any():
                raise ValueError(f"Empty {key} in {name}.")
        for (m, w), subset in frame.groupby(["measure_id", "window_id"], sort=False):
            if m not in mc or w not in wc:
                raise ValueError(f"Missing catalogue definition for {m!r}, {w!r} in {name}.")
            if missing := {"start_s", "stop_s", "closed"} - wc[w].keys():
                raise ValueError(f"Missing window definition for {w!r}: {sorted(missing)}.")
            measure = {k: v for k, v in mc[m].items() if k != "frequency_indices"}
            if not subset.unit.eq(measure.get("unit")).all():
                raise ValueError(f"Observation unit disagrees with catalogue for {m}.")
            if estimator:
                measure["source_estimator_settings"] = estimator
            _register(measures, m, measure)
            _register(windows, w, {k: wc[w][k] for k in ("start_s", "stop_s", "closed")})
            _register(supports, (m, w), {"time_s": wc[w].get("time_s")})
        frame["source"] = name
        if params.level == "pooled_trials" and "identity_status" not in frame:
            statuses = {s: "resolved" if _encoded_site_is_resolved(s) else "ambiguous" for s in frame.site_id.unique()}
            frame["identity_status"] = frame.site_id.map(statuses)
        frame["_native_fs"] = meta.get("native_sampling_frequency_hz", np.nan)
        if "implantation_id" not in frame:
            frame["implantation_id"] = meta.get("implantation_id")
        for col, default in (("anchor_code", ""), ("anchor_sample", pd.NA), ("anchor_onset_s", float("nan"))):
            if col not in frame:
                frame[col] = default
        frames.append(frame)
    if missing := selected - supports.keys():
        raise ValueError(f"No observations for selected measure/window pairs: {sorted(missing)}.")
    observations = pd.concat(frames, ignore_index=True)
    if params.trial_correspondence:
        observations = _apply_trial_map(observations, params.trial_correspondence)
    observations["anchor_code"] = observations.anchor_code.fillna("")
    native_fs = observations.pop("_native_fs")
    derive_onset = observations.anchor_onset_s.isna() & observations.anchor_sample.notna() & native_fs.gt(0)
    if derive_onset.any():
        observations.loc[derive_onset, "anchor_onset_s"] = (
            observations.loc[derive_onset, "anchor_sample"].astype(float) / native_fs[derive_onset]
        )
    if params.site_correspondence:
        keys = ["recording_id", "site_id"]
        mapping = _read_map(params.site_correspondence, keys, ["canonical_site_id"])
        observations = observations.merge(mapping[keys + ["canonical_site_id"]], on=keys,
                                          how="left", validate="many_to_one")
        mapped = observations.pop("canonical_site_id")
        observations.loc[mapped.notna(), "identity_status"] = "resolved"
        observations["site_id"] = mapped.fillna(observations.site_id)
    metadata = dict(sources=sources, measure_catalog=measures, window_catalog=windows,
                    sampled_windows=[dict(measure_id=m, window_id=w, **v) for (m, w), v in supports.items()])
    return observations, metadata


def identify_trials(frame, params):
    """Local trial IDs never cross a source boundary. Only native keys may join producers."""
    labels = {c.label_column for c in params.contrasts if c.label_column}
    cols = ["anchor_sample", "anchor_code", "anchor_onset_s"]
    if missing := labels - set(frame):
        raise ValueError(f"Missing stored label columns: {sorted(missing)}.")
    trials = frame[LOCAL_TRIAL + cols + sorted(labels)].drop_duplicates().copy()
    if trials.duplicated(LOCAL_TRIAL).any():
        raise ValueError("Conflicting anchors or labels for the same source trial.")
    trials["trial_key"] = trials.trial_id
    groups = {}
    for recording, rows in frame.groupby("recording_id", sort=False):
        axis = trials.loc[trials.recording_id == recording]
        if axis.source.nunique() > 1:
            for _, local in axis.groupby("source"):
                if anchor_key_status(local) != "unique":
                    raise ValueError(f"Cross-producer matching requires unique native anchors in {recording}.")
            trials.loc[axis.index, "trial_key"] = [
                json.dumps([int(s), c]) for s, c in zip(axis.anchor_sample, axis.anchor_code)
            ]
        if params.level == "recording":
            groups[recording] = recording
        else:
            entities = parse_entities(Path(recording))
            if not {"sub", "task"} <= entities.keys():
                raise ValueError(f"Pooling requires BIDS subject and task in {recording}.")
            implants = rows.implantation_id.drop_duplicates().tolist()
            if len(implants) != 1:
                raise ValueError(f"Inconsistent implantation_id in {recording}.")
            implant = entities.get("ses") if pd.isna(implants[0]) else implants[0]
            groups[recording] = json.dumps([entities["sub"], entities.get("ses"), implant, entities["task"]])
    observations = frame.merge(trials[LOCAL_TRIAL + ["trial_key"]], on=LOCAL_TRIAL, validate="many_to_one")
    observations["group_id"] = observations.recording_id.map(groups)
    if observations.duplicated(["recording_id", "trial_key", *CELL]).any():
        raise ValueError("Duplicate observation for a recording, trial, site, measure and window.")
    if params.level == "pooled_trials":
        for _, group in observations.groupby("group_id"):
            if group.recording_id.nunique() > 1 and (
                "identity_status" not in group or not group.identity_status.eq("resolved").all()
            ):
                raise ValueError("Pooling ambiguous local sites requires an explicit site correspondence.")
    return observations, trials, groups
