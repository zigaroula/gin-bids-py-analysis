# Time-Frequency Condition Test

`time_frequency_condition_test` computes subject-level condition contrasts from
stored `time_frequency` derivatives.

## Processing Summary

For each subject group, the processor:

1. loads one `time_frequency` `.h5` or `.mat` derivative, or compatible derivatives from several runs;
2. selects stored, raw, or baseline-corrected TF power;
3. optionally applies grand-average baseline subtraction;
4. maps stored TFR trials to behavior rows with a `TableTrialResolver`;
5. optionally keeps a strict time window (`t > min & t < max`);
6. computes condition means, SEM, difference, t-values, p-values, and masks.

The output maps use:

```text
channel x frequency x time
```

See `scripts/run_time_frequency_condition_test.py` for an editable runner.

## Pool Trials Across Runs

`run_aggregation="recording"` expects one TFR per group. With
`run_aggregation="pooled_trials"`, put the TFR files for one subject, session,
task and source description in one `BIDSFileGroup`, along with their companion
tables. The runner groups these entities automatically.

The resolver sees the original anchor of each retained trial and matches its
condition inside the corresponding run. The processor checks the time and
frequency axes and the TFR settings, pools trials by channel name, then
computes the condition effect. A channel omitted from a run contributes no
trials from that run. `min_trials_per_condition` applies per channel,
frequency and time cell. When generating subject permutations, pooled trials
are shuffled within their own run. The derivative records all TFR sources.

To match Meta Insula's PBLT Welch contrast, use `run_aggregation="pooled_trials"`,
`power_mode="raw"`, `equal_var=False`, `min_trials_per_condition=3` and
`p_value_correction_method="none"`. Resolve the two conditions directly from
the matching `events.tsv` code column. The sign of the statistic follows A − B.

## Downstream Group Analysis

Use `time_frequency_condition_test_group` to aggregate channel-level subject
outputs into ROI maps. The default group metric is `t_values`; condition means
and mean differences can also be aggregated.

See [Time-Frequency Condition Test Group](./time_frequency_condition_test_group.md).
