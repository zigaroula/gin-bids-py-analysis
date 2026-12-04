"""Oriented two-sample tests and multiplicity families on scalar trial measures."""

import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

from bidsforge.processing.utils.statistics import correct_p_values


def compare_cell(cell, contrast, params):
    finite = cell.status.eq("ok") & np.isfinite(cell.value)
    assigned = cell.condition.notna()
    row = {"n_unassigned": int((~assigned).sum()), "effect": np.nan,
           "statistic_name": "U" if params.test == "mannwhitney" else "t",
           "statistic": np.nan, "p_raw": np.nan, "status": "insufficient_values"}
    samples = []
    center = np.median if params.test == "mannwhitney" else np.mean
    for side, label in (("a", contrast.condition_a), ("b", contrast.condition_b)):
        selected = cell.condition.eq(label)
        values = cell.loc[selected & finite, "value"].to_numpy(dtype=float)
        samples.append(values)
        row[f"n_{side}"] = len(values)
        row[f"n_invalid_{side}"] = int((selected & ~finite).sum())
        row[f"center_{side}"] = center(values) if len(values) else np.nan
    row["effect"] = row["center_a"] - row["center_b"]
    row["effect_sign"] = np.sign(row["effect"])
    if min(map(len, samples)) >= params.min_per_condition:
        if params.test == "mannwhitney":
            statistic, p = mannwhitneyu(*samples, alternative="two-sided", method="auto")
        else:
            statistic, p = ttest_ind(*samples, equal_var=False, alternative="two-sided")
        if np.isfinite(statistic) and np.isfinite(p):
            row.update(statistic=statistic, p_raw=p, status="ok")
        else:
            row["status"] = "undefined_statistic"
    return row


def correct_families(rows: pd.DataFrame, params) -> pd.DataFrame:
    rows = rows.copy()
    fixed_axis = "window_id" if params.family_axis == "measures" else "measure_id"
    keys = ["group_id", "site_id", "contrast", "test", fixed_axis]
    rows["p_adjusted"] = np.nan
    rows["testable"] = rows.status.eq("ok")
    rows["significant"] = pd.Series(pd.NA, dtype="boolean", index=rows.index)
    rows["response"] = "not_testable"
    rows["family_size"] = 0
    rows["family_id"] = ""
    for key, family in rows.groupby(keys, sort=False):
        valid = family.index[family.testable]
        rows.loc[family.index, "family_id"] = json.dumps([params.family_axis, *key], ensure_ascii=False)
        rows.loc[family.index, "family_size"] = len(valid)
        adjusted = correct_p_values(rows.loc[valid, "p_raw"].to_numpy(), method=params.correction)
        significant = adjusted < params.alpha
        sign = rows.loc[valid, "effect_sign"].to_numpy()
        rows.loc[valid, "p_adjusted"] = adjusted
        rows.loc[valid, "significant"] = significant
        rows.loc[valid, "response"] = np.select(
            [~significant, sign > 0, sign < 0],
            ["non_significant", "positive", "negative"], default="zero_effect",
        )
    return rows
