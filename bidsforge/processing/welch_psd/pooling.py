import hashlib
import json

import numpy as np
import pandas as pd

from bidsforge.processing.tfr_band_measures.identity import relative_bids_path

from .io import WelchPSDResult


def _window_definition(meta):
    return {k: meta["parameters"][k] for k in (
        "recording_window_id", "start_event", "stop_event", "measured_events_only", "events_source",
    )}


def _physical_welch(settings):
    fs = settings["fs_hz"]
    return (settings["n_per_seg"] / fs, settings["hop"] / fs, settings["n_fft"] / fs,
            *(settings[k] for k in ("window", "detrend", "scaling", "average", "return_onesided")))


def pool_welch_psds(results, frequency_range_hz=None):
    """Combine recording intervals by electrical site in linear V²/Hz, before fitting."""
    results = list(results)
    if not results:
        raise ValueError("No recording spectra to pool.")
    if frequency_range_hz is not None:
        lo, hi = frequency_range_hz
        if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
            raise ValueError("Invalid pooling frequency range.")
    first = results[0].metadata
    implant = first.get("implantation_id") or first.get("session")
    sessions = {r.metadata["session"] for r in results}
    session = first["session"] if len(sessions) == 1 else None
    compatible_fields = ["subject", "task", "unit", "montage_mode"]
    if first["montage_mode"] == "bipolar":
        compatible_fields.append("bipolar_direction")
    identifiers = [r.metadata.get("recording_id") for r in results]
    if len(set(identifiers)) != len(results):
        raise ValueError("Duplicate recording in PSD pool.")
    grid = reference_settings = None
    masks = []
    for r in results:
        m = r.metadata
        if m["observation_kind"] != "recording" or len(r.observations) != 1:
            raise ValueError("Pooling requires one recording interval per run.")
        if (m.get("implantation_id") or m["session"]) != implant:
            raise ValueError(f"Incompatible implantation_id for {m['recording_id']}.")
        if len(sessions) > 1:
            # A stored ID distinct from the session also attests an explicit override in older files.
            explicit = m["parameters"].get("implantation_id")
            if explicit is None and m.get("implantation_id") != m["session"]:
                explicit = m.get("implantation_id")
            if explicit is None or explicit != implant:
                raise ValueError("Pooling across sessions requires an explicit implantation_id for every recording.")
        for k in compatible_fields:
            if m[k] != first[k]:
                raise ValueError(f"Incompatible {k} for {m['recording_id']}.")
        if _window_definition(m) != _window_definition(first):
            raise ValueError("Incompatible recording window definitions.")
        f = r.frequency_hz
        if frequency_range_hz is None:
            mask = np.ones(f.size, dtype=bool)
        else:
            if lo < f[0] or hi > f[-1]:
                masks.append(None)
                continue
            mask = (f >= lo) & (f <= hi)
        if not mask.any():
            masks.append(None)
            continue
        physical = _physical_welch(m["welch"])
        if grid is None:
            grid, reference_settings = f[mask], physical
        elif not np.array_equal(grid, f[mask]) or physical != reference_settings:
            raise ValueError(f"Incompatible Welch settings or frequency grid for {m['recording_id']}.")
        masks.append(mask)
    if grid is None:
        raise ValueError(f"No run covers the requested frequency range: {identifiers}.")

    sites = pd.concat([r.sites for r in results], ignore_index=True).drop_duplicates("site_id").reset_index(drop=True)
    total = np.zeros((1, len(sites), grid.size))
    weights = np.zeros((1, len(sites)), dtype=np.int64)
    durations = np.zeros_like(weights, dtype=float)
    audit, sources = [], {}
    for r, mask, recording in zip(results, masks, identifiers, strict=True):
        idx = dict(zip(r.sites.site_id, range(len(r.sites))))
        obs = r.observations.iloc[0]
        sources[recording] = dict(metadata=r.metadata, start_sample=int(obs.start_sample),
                                  stop_sample=int(obs.stop_sample), status=obs.status)
        if r.stored_path is not None and "derivatives" in r.stored_path.parts:
            sources[recording]["source_psd"] = relative_bids_path(r.stored_path, derivative=True)
        for j, site in enumerate(sites.site_id):
            weight = 0
            reason = "outside_frequency_range" if mask is None else "site_absent"
            if mask is not None and site in idx:
                k = idx[site]
                spectrum = r.psd[0, k, mask]
                reason = r.status[0, k]
                if reason == "ok":
                    if (r.n_segments[0, k] > 0 and np.isfinite(spectrum).all()
                            and (spectrum >= 0).all()):
                        weight = int(r.n_segments[0, k])
                        total[0, j] += spectrum * weight
                        durations[0, j] += r.usable_duration_s[0, k]
                        weights[0, j] += weight
                    else:
                        reason = "invalid_psd"
            audit.append((recording, site, weight, reason))
    np.divide(total, weights[..., None], out=total, where=weights[..., None] > 0)
    total[weights == 0] = np.nan
    signature = json.dumps([sorted(identifiers), frequency_range_hz, _window_definition(first),
                            implant, reference_settings, sorted(sites.site_id)], sort_keys=True)
    group_id = "pool" + hashlib.sha256(signature.encode()).hexdigest()[:16]
    entities = dict(sub=first["subject"], proc=group_id)
    for k, v in (("ses", session), ("task", first["task"])):
        if v:
            entities[k] = v
    contributions = pd.DataFrame(audit, columns=["recording_id", "site_id", "n_segments", "status"])
    meta = {k: first[k] for k in ("subject", "task", "unit", "montage_mode", "dimension_order")}
    direction = first["bipolar_direction"] if first["montage_mode"] == "bipolar" else None
    meta.update(session=session, implantation_id=implant, bipolar_direction=direction,
                observation_kind="aggregate", group_id=group_id, output_entities=entities,
                frequency_range_hz=frequency_range_hz, sources=sources,
                contributors=contributions.loc[contributions.n_segments > 0, "recording_id"].unique().tolist())
    observations = pd.DataFrame([dict(observation_id=group_id, window_id=first["parameters"]["recording_window_id"])])
    return WelchPSDResult(source_group=results[0].source_group, output_entities=entities, metadata=meta,
                          observations=observations, sites=sites, frequency_hz=grid, psd=total,
                          n_segments=weights, usable_duration_s=durations,
                          status=np.where(weights > 0, "ok", "no_usable_run").astype(object),
                          contributions=contributions)
