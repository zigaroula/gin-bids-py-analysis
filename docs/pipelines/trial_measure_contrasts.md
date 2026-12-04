# Trial measure contrasts

Compare two conditions on named scalar measures and windows from version 1
`trial_measures` HDF5 tables. Pass all measure files for one analysis in a
single `BIDSFileGroup`. Its primary is a measure file. Its secondaries may
include further measure files and BIDS TSV/CSV tables for a resolver.

```python
from pathlib import Path

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.trial_measure_contrasts import (
    TrialMeasureContrastsParams, TrialMeasureContrastsProcessing,
    TrialMeasureContrastsWriter, TrialMeasureContrastsWriterParams,
)

root = Path("path/to/bids")
files = [BIDSFile.from_path(p) for p in sorted(
    (root / "derivatives" / "tfr_band_measures" / "sub-01").rglob("*_measures.h5")
)]
group = BIDSFileGroup(files[0], files[1:])
params = TrialMeasureContrastsParams(
    contrasts=[dict(name="target_vs_standard", condition_a="target", condition_b="standard",
                    codes_a=["1"], codes_b=["2"],
                    measures=["tfr_alpha_integral"], windows=["post_0_1"])],
    level="pooled_trials",
)
processor = TrialMeasureContrastsProcessing(params)
writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=root))
result = processor.process_group(group)
path = writer.write(result)
```

Replace the example codes with the anchor codes for your conditions.
Measure and window identifiers and their case come from the input catalogues. Each contrast selects
the Cartesian product of its measures and windows. Keep the default
`level="recording"` for separate run results. Pooling preserves subject,
session, implantation (session by default) and task. A site can contribute in
just one run. Input files in a group must come from the same BIDS dataset.

## Assigning conditions

- **Codes.** Supply disjoint `codes_a` and `codes_b` as above. A trial with an
  unselected or missing code has an exclusion reason in the audit. Repeated
  native anchors for a selected code require an explicit trial correspondence.
- **BIDS tables.** Replace the code lists with `resolver=TableTrialResolver(...)`
  from `bidsforge.processing.utils.trial_resolver` and pass the tables as
  secondaries. Set its condition rules and column names to match the tables.
  The processor matches separately for each recording. It requires unique
  native keys for matching, a unique compatible onset within the resolver's
  tolerance, and a shared trial ID when joining separate event and label
  tables. A trial can have several event rows. The onset and code resolve the
  anchor within its acquisition. A single analysis can use rows containing both onset and label
  alongside trials whose label is joined by ID. A blank or `n/a` ID cannot link tables. If two
  selected anchors match the same behavioural trial ID, both are audited as ambiguous.
  Trials with an unresolved or ambiguous match remain in the audit.
- **Established labels.** Use `label_column="column_name"` for an existing,
  verified per-trial condition label in the measure file. Values must agree
  across rows for the same trial.

Local trial IDs can repeat across sources. Each contrast resolves only the producers
that supply its selected measures and windows. To combine producers for a recording,
each source must give unique (native sample, code) pairs. The audit preserves
the original trial IDs in `source_trials`. For legacy inputs provide
`trial_correspondence=Path(...)` pointing to a TSV with `source`, `recording_id`,
`trial_id`, `anchor_sample`, `anchor_code` and optionally `anchor_onset_s`.
Use dataset-relative source paths such as `derivatives/pipeline/sub-01/...`.
Mappings supplement missing anchors, disambiguate duplicated native keys and
must agree with already unique recorded keys.
Earlier TFRs computed TSV anchor samples by rounding the onset. If this gives
a different sample from the original events table, regenerate the TFR and its
band measures before combining them with Welch-derived measures.
For multi-run pooling of local sites use `site_correspondence=Path(...)`
with TSV columns `recording_id`, `site_id` (input) and `canonical_site_id`.

## Reading the derivative

The writer places the contrast TSV, JSON sidecar and trial audit TSV under
`derivatives/trial_measure_contrasts/`. Each publication returns a TSV in an immutable
version directory alongside its JSON and audit. The group's `*.current.json` manifest
selects the current version atomically. Its `contrast_file` is relative to the manifest.
Use `writer.get_output_path(group)` to reopen
the current TSV, or keep the path returned by `write` to reopen an exact version.
Earlier unversioned results can still be read at their original paths.
Paths to resolver tables within the input dataset are relative to its root.
The JSON records the parameters,
SciPy version, source files, recording groups, measure definitions and actual
sampled windows. `recording_groups_by_contrast` gives the group of each contributing
recording for each contrast. `recording_groups` retains entries with one group across
their contrasts. The audit filename is stored in `audit_file`. Use separate
`output_description` values to give analyses of the same inputs independent current versions.

Each result row identifies a group, site, contrast, measure and window.
Recording-level results also include `recording_id` for anatomical joins.
`n_a` and `n_b` count finite observations with status `ok`. The two
`n_invalid_*` columns count assigned observations removed from each side,
and `n_unassigned` counts observations excluded during condition assignment.
`effect` is the difference A−B in medians for Mann–Whitney (U for A) or
means for Welch (t). Both tests are two-sided. The minimum per condition
defaults to two. For Mann–Whitney, `min_per_condition=1` also permits testing
when a condition has a single valid observation. Welch requires at least two
valid observations per condition.

`family_axis="measures"` corrects across the selected measures at fixed
group, site, contrast, test and window. With `"windows"`, the measure stays
fixed while windows vary. `family_size` counts only finite, testable p-values.
Corrections are `fdr_bh` (default), `bonferroni` and `none`.
Significance requires `p_adjusted < alpha`. Untestable rows have missing
significance and `response="not_testable"`. To calculate a response proportion,
select the group, contrast, measure and window, then count unique sites for
the chosen response and divide by unique testable sites.

