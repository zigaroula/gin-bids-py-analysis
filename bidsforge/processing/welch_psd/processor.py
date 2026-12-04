from pathlib import Path
import re

import numpy as np
import pandas as pd
import scipy

from bidsforge.bids.helpers import parse_entities
from bidsforge.bids.matching import entities_compatible
from bidsforge.processing.base import BaseProcessing
from bidsforge.processing.tfr_band_measures.identity import electrical_sites, relative_bids_path
from bidsforge.processing.utils.channels import build_montage_with_contacts, select_channels_for_montage
from bidsforge.processing.utils.epoching import extract_anchor_events_with_mne
from bidsforge.processing.utils.input_events import resolve_input_events

from .dsp import estimate_site, welch_settings
from .io import WelchPSDResult
from .params import WelchPSDParams


def _observations(raw, group, params, fs):
    trial_mode = params.observation_kind == "trial"
    codes = set(params.anchor_event_codes)
    for bound in (params.start_event, params.stop_event):
        if bound:
            codes.update(bound.codes)
    events, samples, provenance = [], [], {}
    if codes:
        source = resolve_input_events(group, raw, params.events_source, measured_only=params.measured_events_only)
        provenance = source.metadata()
        if source.event_file:
            provenance["events_file"] = relative_bids_path(source.event_file, derivative=False)
        exact = source.onset_precision == "exact_time"
        events, samples = extract_anchor_events_with_mne(
            raw, anchor_codes=codes, raw_annotations=source.events if exact else None,
            prefer_native_samples=True,
        )
        if not exact:
            samples -= raw.first_samp

    rows = []
    if trial_mode:
        for index, (event, sample) in enumerate(zip(events, samples, strict=True)):
            onset = event.onset_s if exact else sample / fs
            for window in params.windows:
                start = sample + round(window.start_s * fs)
                stop = sample + round(window.stop_s * fs)
                status = "outside_recording" if start < 0 or stop > raw.n_times else "ok"
                rows.append((str(index), sample, event.code, onset, window.name, start, stop, status))
    else:
        def resolve(bound, default):
            if bound is None:
                return default
            matching = [sample for event, sample in zip(events, samples) if event.code in bound.codes]
            if not matching:
                return None
            sample = min(matching) if bound.occurrence == "first" else max(matching)
            return int(np.clip(sample + round(bound.offset_s * fs), 0, raw.n_times))

        start = resolve(params.start_event, 0)
        stop = resolve(params.stop_event, raw.n_times)
        status = "ok"
        if start is None or stop is None:
            status = "missing_event_bound"
        elif stop <= start:
            status = "empty_interval"
        rows.append(("", None, "", np.nan, params.recording_window_id,
                     -1 if start is None else start, -1 if stop is None else stop, status))

    frame = pd.DataFrame(rows, columns=["trial_id", "anchor_sample", "anchor_code", "anchor_onset_s",
                                        "window_id", "start_sample", "stop_sample", "status"])
    frame.insert(0, "observation_id", [str(i) for i in range(len(rows))])
    frame = frame.astype({"anchor_sample": "Int64", "anchor_onset_s": "float64",
                          "start_sample": "int64", "stop_sample": "int64"})
    return frame, provenance


def _exclusions(raw, fs):
    spans = []
    for annotation in raw.annotations:
        description = annotation["description"].casefold()
        onset = annotation["onset"] - raw.first_time
        start = round(onset * fs)
        if description.startswith(("bad", "edge")):
            stop = round((onset + annotation["duration"]) * fs)
        elif description.startswith(("new segment/", "comment/concat_file_start:", "comment/concat_file_end:")):
            stop = start
        elif gap := re.fullmatch(r"(?:comment/)?concat_gap_zero_fill: (\d+) samples", description):
            stop = start + int(gap[1])
        else:
            continue
        spans.append((start, stop, set(annotation.get("ch_names", ()))))
    return spans


def _voltage_channels(raw, group):
    names = [name for name, kind in zip(raw.ch_names, raw.get_channel_types())
             if kind in {"eeg", "seeg", "ecog", "dbs"} and name not in raw.info["bads"]]
    tables = [f for f in group.secondaries if f.suffix == "channels" and f.extension == ".tsv"
              and entities_compatible(f.entities, group.primary.entities)]
    if len(tables) > 1:
        raise ValueError("Multiple compatible channels.tsv tables.")
    if not tables:
        return names, None
    with tables[0].ensure_loaded() as rows:
        eligible = {row["name"] for row in rows if row["type"].upper() in {"SEEG", "ECOG", "DBS"}
                    and row.get("status", "").lower() != "bad"}
    return [name for name in names if name in eligible], relative_bids_path(tables[0].path, derivative=False)


class WelchPSDProcessing(BaseProcessing):
    def __init__(self, params: WelchPSDParams):
        self.params = params

    def process_group(self, group, progress_tracking_position=0):
        p = self.params
        recording = relative_bids_path(group.primary.path, derivative=False)
        entities = parse_entities(Path(recording))
        with group.primary.ensure_loaded(preload=False) as raw:
            fs = float(raw.info["sfreq"])
            settings = welch_settings(p, fs)
            freq = np.fft.rfftfreq(settings["n_fft"], 1/fs)
            observations, event_meta = _observations(raw, group, p, fs)
            names, channels_file = _voltage_channels(raw, group)
            empty, names = select_channels_for_montage(
                np.empty((len(names), 0)), names, p.channels_for_montage, p.channels_to_exclude_for_montage)
            _, labels, pairs = build_montage_with_contacts(
                empty, names, p.montage_mode, p.bipolar_direction, p.bipolar_storage)
            montage = dict(montage_mode=p.montage_mode.value, bipolar_direction=p.bipolar_direction.value,
                           bipolar_storage=p.bipolar_storage.value)
            sites = electrical_sites(labels, pairs, montage, recording, recording)
            contacts = pairs if pairs is not None else [(name,) for name in labels]
            sites["positive_contact"] = [c[0] for c in contacts]
            sites["negative_contact"] = [c[1] if len(c) == 2 else "" for c in contacts]
            exclusions = _exclusions(raw, fs)
            shape = (len(observations), len(sites))
            psd = np.full((*shape, freq.size), np.nan)
            counts = np.zeros(shape, dtype=np.int64)
            durations = np.zeros(shape)
            statuses = np.empty(shape, dtype=object)
            for i, obs in enumerate(observations.itertuples()):
                statuses[i] = obs.status
                if obs.status != "ok":
                    continue
                start, stop = obs.start_sample, obs.stop_sample
                # One window for all trial sites, bounded memory for long continuous recordings.
                if stop == start:
                    statuses[i] = "too_short"
                    continue
                block_size = max(1, 4_000_000 // (2 * (stop-start)))
                for first in range(0, len(sites), block_size):
                    block = contacts[first:first + block_size]
                    picks = list(dict.fromkeys(name for pair in block for name in pair))
                    data = dict(zip(picks, raw.get_data(picks=picks, start=start, stop=stop)))
                    for j, pair in enumerate(block, first):
                        signal = data[pair[0]].copy() if len(pair) == 1 else data[pair[0]] - data[pair[1]]
                        boundaries = []
                        for a, b, channels in exclusions:
                            if channels and channels.isdisjoint(pair):
                                continue
                            if a == b and start < a < stop:
                                boundaries.append(a-start)
                            elif b > start and a < stop:
                                signal[max(0, a-start):min(stop, b)-start] = np.nan
                        psd[i, j], counts[i, j], durations[i, j], statuses[i, j] = estimate_site(
                            signal, settings, boundaries)

        metadata = dict(
            observation_kind=p.observation_kind, recording_id=recording, subject=entities["sub"],
            session=entities.get("ses"), task=entities.get("task"),
            implantation_id=p.implantation_id or entities.get("ses"), unit="V^2/Hz",
            native_sampling_frequency_hz=fs, welch=settings, scipy_version=scipy.__version__,
            channels_file=channels_file,
            dimension_order="observation x site x frequency", parameters=p.model_dump(mode="json"),
            window_catalog={w.name: dict(start_s=w.start_s, stop_s=w.stop_s, closed="left")
                            for w in p.windows},
            **montage, **event_meta,
        )
        return WelchPSDResult(source_group=group, metadata=metadata, frequency_hz=freq, psd=psd,
                              sites=sites, observations=observations, status=statuses,
                              n_segments=counts, usable_duration_s=durations)

    def pool_recordings(self, groups, frequency_range_hz=None):
        """Estimate one interval per raw group, then pool on its common physical grid."""
        from .pooling import pool_welch_psds

        return pool_welch_psds([self.process_group(group) for group in groups], frequency_range_hz)
