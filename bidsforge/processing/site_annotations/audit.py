"""Pairwise comparisons of unique anatomical sites."""
from itertools import combinations

import numpy as np
import pandas as pd

METHOD_KEY = ["method_id", "version", "space"]
XYZ = ["x_mm", "y_mm", "z_mm"]
DETAIL = ["site_id", "selected_a", "selected_b", "selection_disagreement", "region_a", "region_b",
          "region_agreement", "region_reason", "distance_mm", "position_disagreement", "coordinate_reason"]
COUNTS = ["n_union", "n_a", "n_b", "n_intersection", "n_only_a", "n_only_b",
          "n_region_evaluable", "n_region_agree", "n_position_evaluable", "n_position_disagree"]


def concordance(annotations, threshold_mm=1e-6):
    if not np.isfinite(threshold_mm) or threshold_mm < 0:
        raise ValueError("Position threshold must be finite and nonnegative.")
    prefix = [f"{k}_{side}" for side in "ab" for k in METHOD_KEY]
    details, counts = [], []
    for (ka, a), (kb, b) in combinations(annotations.groupby(METHOD_KEY, sort=False), 2):
        names = dict(zip(prefix, ka + kb))
        a, b = a.set_index("site_id"), b.set_index("site_id")
        if not a.index.is_unique or not b.index.is_unique:
            raise ValueError("Concordance requires one row per method and site.")
        union = a.index[a.selected].union(b.index[b.selected], sort=False)
        a, b = a.reindex(union), b.reindex(union)
        sa, sb = a.selected.eq(True), b.selected.eq(True)
        frame = pd.DataFrame(dict(selected_a=sa, selected_b=sb, selection_disagreement=sa != sb,
                                  region_a=a.region, region_b=b.region))
        region_ok = a.region.fillna("").ne("") & b.region.fillna("").ne("")
        frame["region_agreement"] = a.region.eq(b.region).astype("boolean").where(region_ok)
        frame["region_reason"] = np.where(region_ok, "comparable", "missing_region")
        located = (a[XYZ].notna().all(axis=1) & b[XYZ].notna().all(axis=1))
        known = a.coordinate_frame.fillna("").ne("") & b.coordinate_frame.fillna("").ne("")
        same = a.coordinate_frame.eq(b.coordinate_frame)
        position_ok = located & known & same
        frame["coordinate_reason"] = np.select(
            [~located, ~known, ~same], ["missing_coordinates", "unknown_frame", "different_frame"],
            default="comparable")
        frame["distance_mm"] = np.linalg.norm(a[XYZ].to_numpy(float) - b[XYZ].to_numpy(float), axis=1)
        frame["distance_mm"] = frame.distance_mm.where(position_ok)
        frame["position_disagreement"] = frame.distance_mm.gt(threshold_mm).astype("boolean").where(position_ok)
        details.append(frame.reset_index().assign(**names))
        counts.append(dict(**names, n_union=len(union), n_a=sa.sum(), n_b=sb.sum(),
                           n_intersection=(sa & sb).sum(), n_only_a=(sa & ~sb).sum(), n_only_b=(sb & ~sa).sum(),
                           n_region_evaluable=region_ok.sum(), n_region_agree=frame.region_agreement.sum(),
                           n_position_evaluable=position_ok.sum(), n_position_disagree=frame.position_disagreement.sum()))
    columns = prefix + DETAIL
    detail = pd.concat(details, ignore_index=True)[columns] if details else pd.DataFrame(columns=columns)
    return detail, pd.DataFrame(counts, columns=prefix + COUNTS)
