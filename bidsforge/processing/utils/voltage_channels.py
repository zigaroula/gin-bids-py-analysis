from bidsforge.bids.matching import entities_compatible
from bidsforge.processing.tfr_band_measures.identity import relative_bids_path


def voltage_channels(raw, group):
    """Return eligible intracranial channels in the order stored in the signal file."""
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
