# Time-Frequency Condition Test Group Pipeline

The `time_frequency_condition_test_group` pipeline aggregates channel-level
`time_frequency_condition_test` outputs into group-level ROI statistics on
time-frequency maps.

## Objective

Use this pipeline after subject-level `time_frequency_condition_test` when you
want ROI-level condition contrast maps across subjects and channels.

The default metric is `t_values`. The pipeline can also aggregate mean
differences and per-condition mean activity maps.

## Processing Summary

1. Query subject-level `time_frequency_condition_test` stats files.
2. Split them into compatible groups with `build_time_frequency_condition_test_compatible_groups`.
3. Resolve ROI contributions from atlas metadata or manual channel maps.
4. Extract the requested channel-level TF metric from each subject file.
5. Apply inclusion thresholds by channel count and subject count.
6. Select channel or subject contributions and compute the ROI mean/SEM and a
   group one-sample t-test vs zero at each frequency/time point.
7. Optionally apply 2-D TF cluster correction.
8. Write group statistics under `derivatives/time_frequency_condition_test_group/`.

The output maps use:

```text
region x frequency x time
```

## Minimal Example

```python
from bidsforge.bids import BIDSDataset
from bidsforge.processing.time_frequency_stats_group.condition_test import (
    TimeFrequencyConditionTestGroupParams,
    TimeFrequencyConditionTestGroupProcessing,
    TimeFrequencyConditionTestGroupWriter,
    TimeFrequencyConditionTestGroupWriterParams,
    build_time_frequency_condition_test_compatible_groups,
)

ds = BIDSDataset("D:/data/bids")
files = ds.get_files(
    scope="time_frequency_condition_test",
    datatype="ieeg",
    suffix="stats",
    extension=".h5",
    desc="tfconditiontestonset",
)
groups = build_time_frequency_condition_test_compatible_groups(
    files,
    primary_condition_metric="t_values",
)

params = TimeFrequencyConditionTestGroupParams(
    primary_condition_metric="t_values",
    roi_mode="manual",
    manual_region_channels={
        "roi_a": {"01": ["A1", "A2"], "02": ["B1"]},
        "roi_b": {"01": ["C1"], "03": ["D1"]},
    },
    min_subjects_per_roi=2,
)

writer = TimeFrequencyConditionTestGroupWriter(
    TimeFrequencyConditionTestGroupWriterParams(
        bids_root=ds.root,
        output_description="tfconditiontestgroup",
    )
)

TimeFrequencyConditionTestGroupProcessing(params).run(groups, writer, n_jobs=1)
```

See `scripts/run_time_frequency_condition_test_group.py` for an editable runner.

## Algorithm Parameters

`TimeFrequencyConditionTestGroupParams`:

| Parameter | Default | Description |
| --- | --- | --- |
| `aggregation_unit` | `"channel"` | Use channel maps directly or give each subject one mean map within each ROI with `"subject"`. |
| `primary_condition_metric` | `"t_values"` | Metric read from each subject file: `t_values`, `mean_difference`, `condition_a_mean`, or `condition_b_mean`. |
| `p_value_correction_method` | `"none"` | `none`, `fdr_bh`, `bonferroni`, or `cluster_permutation`. |
| `significance_alpha` | `0.05` | Threshold used for significance masks. |
| `roi_mode` | required | `atlas` or `manual`. |
| `atlas_name` | `None` | Required when `roi_mode="atlas"`. Must match an electrodes-table column. |
| `manual_region_channels` | `{}` | Required when `roi_mode="manual"`. Shape: `{roi: {subject: [channels]}}`. |
| `min_channels_per_roi` | `1` | Minimum pooled channel count to keep a ROI. |
| `min_subjects_per_roi` | `1` | Minimum unique subject count to keep a ROI. |
| `cluster_permutation_method` | `"custom"` | `custom` uses stored subject permutations; `sign_flip` generates a group sign-flip null. |
| `cluster_threshold_alpha` | `0.05` | Cluster-forming threshold on the group p-map. |
| `cluster_percentile_alpha` | `0.005` | Signed percentile tail used to threshold cluster sums. |
| `n_group_permutations` | `10000` | Number of sign-flip permutations when `cluster_permutation_method="sign_flip"`. |
| `permutation_seed` | `None` | Random seed for sign-flip permutations. |

## ROI Modes

Atlas mode uses electrodes tables referenced by subject-level TF stats
provenance:

```python
TimeFrequencyConditionTestGroupParams(
    primary_condition_metric="t_values",
    roi_mode="atlas",
    atlas_name="MarsAtlas",
)
```

Manual mode is explicit and reproducible:

```python
TimeFrequencyConditionTestGroupParams(
    primary_condition_metric="t_values",
    roi_mode="manual",
    manual_region_channels={
        "roi_a": {"01": ["A1", "A2"], "02": ["B1"]},
    },
)
```

Subject identifiers are normalized in the same style as BIDS participant
labels, so both `"01"` and `"sub-01"` point to subject `01`.

## Equal Subject Weighting

With `aggregation_unit="subject"`, each site contributes to its subject's ROI
mean and each subject mean contributes equally to the group map at each valid
cell. Use `run_aggregation="pooled_trials"` upstream to compute one Welch map
per site across a subject's runs. A repeated site in a subject's ROI is rejected
to prevent treating run-level t maps as separate sites. For Meta Insula parity,
use identical ROI assignments and `primary_condition_metric="t_values"`.

With a single subject, the pipeline writes the ROI mean and contribution counts.
The group SEM, t and p are undefined. The datasets `data/valid_site_count` and
`data/valid_unit_count` count finite channel maps and finite statistical units
respectively at each frequency and time. The contribution labels refer to the
chosen units, while the summary retains the original sites and their files.

## Cluster Correction

Cluster correction is disabled by default. When
`p_value_correction_method="cluster_permutation"`:

- clusters are formed on 2-D frequency/time maps with 8-connectivity;
- observed cluster statistics are sums of the ROI mean source map, not sums of
  the group t-map;
- `cluster_permutation_method="custom"` requires `permuted_t_values` in every
  subject-level condition-test file;
- `cluster_permutation_method="sign_flip"` is available for tests or exploratory
  use when subject-level permutations are absent.
- Subject aggregation uses `sign_flip`. Each draw assigns one sign to the
  subject's whole map within a ROI. Custom permutations are available for
  channel-level `t_values`.

## Writer Parameters

`TimeFrequencyConditionTestGroupWriterParams`:

| Parameter | Default | Description |
| --- | --- | --- |
| `bids_root` | required | Root of the BIDS dataset. |
| `pipeline_label` | `"time_frequency_condition_test_group"` | Derivatives folder name. |
| `output_modality` | `"ieeg"` | BIDS datatype folder. |
| `output_suffix` | `"stats"` | BIDS suffix. |
| `output_description` | `"tfconditiontestgroup"` | Value used in `desc-<value>`. |
| `output_format` | `"hdf5"` | `hdf5` or `matlab`. |

## Outputs

```text
derivatives/time_frequency_condition_test_group/
|-- dataset_description.json
`-- sub-group/
    `-- ieeg/
        `-- sub-group_task-example_desc-tfconditiontestgroup_stats.h5
```

Main groups in the HDF5/MAT output:

| Group | Content |
| --- | --- |
| `axes` | `region`, `frequency_hz`, `time_s`. |
| `data/source_metric` | ROI mean and SEM of the selected source metric. |
| `data/signal_activity` | ROI condition mean and SEM maps. |
| `stats/source_metric` | Group t-values, p-values, corrected p-values, and significant masks. |
| `stats/source_metric_epoch` | One value per ROI after averaging each contribution over frequency/time. |
| `contributions` | ROI contribution labels and per-channel TF maps. |
| `provenance` | Source subject stats files and electrodes files. |

## Compatibility Requirements

Input files must agree on condition labels, frequency axis, time axis,
`power_mode`, `time_selection`, `baseline_grand_average`, task, source `desc`,
selected metric, and the stored TFR and run aggregation settings. Use
`build_time_frequency_condition_test_compatible_groups` rather than manually
batching files; it separates incompatible inputs into independent group runs.

