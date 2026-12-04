# Anatomical site annotations

Use the oriented electrical site to join recording channels, trial measures and contrasts. Each named method assigns its own coordinates, atlas label and regional selection to that site. The calculation reads the electrode tables independently of the spectral analyses.

## From recordings to annotated measures

```python
from pathlib import Path
import pandas as pd

from bidsforge.processing.site_annotations import (
    AnnotationMethod, SiteAnnotations, annotate_sites, recording_inventory,
)
from bidsforge.processing.tfr_band_measures import load_trial_measures

root = Path("path/to/bids")
recordings = sorted(root.glob("sub-*/**/ieeg/*_ieeg.vhdr"))
axis = pd.concat([recording_inventory(path, montage="bipolar",
                                      direction="next_minus_previous", storage="previous")
                  for path in recordings], ignore_index=True)
settings = dict(version="1", space="MNI152NLin2009cAsym",
                table=dict(columns={"label": "example_atlas"}),
                regions={"Area A": "target", "Area B": "other"}, selected_regions=["target"])
methods = [
    AnnotationMethod(method_id="positive", location="bipole", label_rule="positive", **settings),
    AnnotationMethod(method_id="mixed", location="bipole", label_rule="mixed", **settings),
]
result = annotate_sites(root, axis, methods, threshold_mm=1e-6)
folder = result.write(root)
stored = SiteAnnotations.load(folder)
selection = dict(method_id="positive", space=settings["space"], version="1")
measures = load_trial_measures(next((root / "derivatives/tfr_band_measures").rglob("*_measures.h5")))
annotated = stored.join(measures, **selection)
print(stored.counts)
```

`recording_inventory` reads channel names and types from the signal header and the recording's channels TSV when present. Its default montage is next minus previous stored under the previous contact's name. Pass the original ordered `selected_contacts` and the producer's direction and storage to reproduce another selection. `implantation_id` defaults to the session, or to a subject-wide scope for recordings without sessions. Supply an explicit identifier to represent a known implantation.

For an existing derivative, use its actual channel axis. `tfr_inventory(path)` reads a TFR's stored mapping or reconstructs an explicit two-contact label when the montage documents both direction and naming convention. `measure_inventory(path)` reads the site axis of a recording-level Welch PSD, band measure or spectral fit. For a pooled spectrum, use the contributing recordings' inventories. HDF5 TFRs can be inventoried without loading the power arrays.

A single-contact legacy bipolar label retains its file-local key. With the verified original input selection and documented montage settings, use `tfr_inventory(path, selected_contacts=[...])`. The rebuilt output axis must match. Alternatively, pass `correspondence={"A1": ("A2", "A1"), ...}` covering the output axis. `channel_inventory` accepts the same information directly when working with another derivative format. Supply its `source_path` to scope local keys. The channel table preserves the source key so scientific rows with a subsequently resolved identity can still be joined.

## Method definitions

| Setting | Meaning |
| --- | --- |
| `space` | Exact BIDS space entity used to find the electrode TSV/CSV and coordinate sidecar. Use an empty string for a table without a space entity. Other explicit entities must match the recording. |
| `table` | Coordinate source and default label source. Standard roles include `name`, `x`, `y`, `z`, `label`, `reference`, `bipolar_x`, `bipolar_y`, `bipolar_z`, `bipolar_label`. Use `columns` to map a role to its header. The default reference column accepts `bipolar_reference`. |
| `label_table` | Optional separate table for labels. For an external CSV or TSV, set `path` and map the `subject` column. Map `implantation_id` when recordings have a session or explicit implantation. For external coordinates, declare `unit` and `frame`. Record the imported atlas using `atlas_identifier` and `atlas_version`. |
| `name_matching` (table option) | The default `casefold` matches trimmed labels case-insensitively and rejects collisions. Choose `exact` for an export where capitalization distinguishes contacts. |
| `location` | `bipole` prefers an explicitly referenced bipolar coordinate or named pair row, then the midpoint. `positive` and `negative` request a contact anchor. A monopolar site uses its positive contact. |
| `label_rule` | `point` uses the chosen location's label. `positive` or `negative` transfers that contact's label to the site while retaining the configured location. `mixed` starts with the bipolar assignment and anchors to a selected contact when its neighbor maps to a known outside region. |
| `regions`, `selected_regions` | Exact label-to-region dictionary and list of included regions. Classify known outside labels explicitly. Missing labels and unclassified labels have separate statuses. `require_coordinates=True` additionally requires a location in a documented frame. |
| `label_source` | `imported_then_atlas` (default) uses an imported label when available and queries the configured map for a missing label. Choose `atlas` to always query the map at eligible coordinates, or `imported` to use only table labels. Each annotation records the source actually used. |
| `atlas` | Statistical map used for coordinate-based labels. Install `siibra` in the analysis environment. Supply a version-specific parcellation `identifier`, its `version` and siibra `space`. Set `coordinate_frame` only for a documented equivalent name of that same space. Tied maximum labels are ambiguous. |

An external label-table definition can be as small as `dict(path="atlas/labels.tsv", columns={"subject": "participant", "name": "contact", "label": "parcel"})`. Paths can be relative to the BIDS root. The coordinate sidecar supplies BIDS units and frame. Supported units are m, cm and mm. A missing position still permits an imported label. A map query needs coordinates in its declared frame.

## Outputs and group analysis

For a mixed-contact method, `mixed_inside_regions` can include anatomical subregions outside the final selection. For example, a study selecting one subregion can recognize its neighboring subregion as internal when deciding whether to move the anchor. The default internal set is `selected_regions`.

The derivative is under `derivatives/site_annotations/`. Its versioned `provenance.json` records sources, frames, units, method and atlas definitions, selection criteria, distance threshold and paths to the four TSVs. All tables for a run are published together.

| Table | Contents |
| --- | --- |
| `channel_sites.tsv` | Recording and source file, output channel, canonical and source keys, montage, ordered contacts and mapping evidence. |
| `annotations.tsv` | One row per site, method, version and space, including unselected sites. Coordinate and label sources, anchoring, scores and selection outcomes are separate columns. Incompatible observations of the same site across runs require a source or implantation correction. |
| `concordance.tsv` | Union of the two selections for every pair of method definitions. Region agreement and distance are evaluated independently. A distance requires two available positions in the same documented frame. |
| `counts.tsv` | Unique-site selection sizes, intersection, differences and evaluable counts for regional and positional comparisons. |

Use `stored.join(contrasts, **selection)` on a contrast table. The left join preserves scientific columns and index, adding `annotation_*` columns. An unresolved local site retains its measures and has empty anatomical fields. Use `stored.manual_region_channels(**selection, source_files=[...])` to build the existing manual ROI configuration from the exact derived channels entering a group. A subject/channel label reused for another site in those inputs requires splitting the group.
