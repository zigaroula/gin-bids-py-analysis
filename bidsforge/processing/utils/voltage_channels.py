from bidsforge.bids.matching import recording_table_matches
from bidsforge.processing.tfr_band_measures.identity import relative_recording_table_path


def voltage_channels(raw, group):
    """Return eligible intracranial channels in the order stored in the signal file."""
    names = [name for name, kind in zip(raw.ch_names, raw.get_channel_types())
             if kind in {"eeg", "seeg", "ecog", "dbs"} and name not in raw.info["bads"]]
    tables = [f for f in group.secondaries if f.suffix == "channels" and f.extension == ".tsv"
              and recording_table_matches(group.primary.entities, f.entities)]
    if len(tables) > 1:
        raise ValueError("Multiple compatible channels.tsv tables.")
    if not tables:
        return names, None
    with tables[0].ensure_loaded() as rows:
        eligible = {row["name"] for row in rows if row["type"].upper() in {"SEEG", "ECOG", "DBS"}
                    and row.get("status", "").lower() != "bad"}
    return [name for name in names if name in eligible], relative_recording_table_path(tables[0].path, group.primary.path)
