"""Locate an electrical site and apply one anatomical selection method."""
from dataclasses import dataclass
import math

import numpy as np

from .sources import MISSING


def _xyz(row, prefix, unit):
    factor = {"mm": 1, "cm": 10, "m": 1000}.get(unit)
    if factor is None:
        return None
    try:
        values = tuple(float(row[prefix + axis].replace(",", ".")) * factor for axis in "xyz")
    except (KeyError, ValueError):
        return None
    return values if all(map(math.isfinite, values)) else None


def _label(row, key):
    value = row.get(key, "")
    return "" if value.casefold() in MISSING else value


def _unique(values, site, field):
    candidates = {value for value in values if value}
    if len(candidates) > 1:
        raise ValueError(f"Conflicting {field} for {site.site_id}: {candidates}")
    return next(iter(candidates), None)


def _bipolar_values(table, positive, negative, site, extract):
    values = []
    for a, b in ((positive, negative), (negative, positive)):
        row = table.row(a)
        reference = row.get("reference")
        if reference and table.same_contact(reference, b):
            values.append(extract(row, "bipolar_"))
        # A compound display label is only reversible for separator-free contact names.
        if not any(char in a + b for char in "-−–"):
            for separator in ("-", "−", "–"):
                named = table.row(a + separator + b)
                if named:
                    values.append(extract(named, ""))
    return _unique(values, site, "bipolar entries")


@dataclass(frozen=True)
class Point:
    xyz: tuple | None
    source: str
    contact: str
    label: str


def _points(site, geom, labels):
    a, b = site.positive_contact, site.negative_contact
    points = {}
    for pole, key, contact in (("positive", a, site.positive_contact), ("negative", b, site.negative_contact)):
        xyz = _xyz(geom.row(key), "", geom.unit)
        points[pole] = Point(xyz, "contact" if xyz else "unavailable", contact,
                             _label(labels.row(key), "label") if labels else "")
    if not b:
        points["bipole"] = points["positive"]
        return points
    xyz = _bipolar_values(geom, a, b, site, lambda row, prefix: _xyz(row, prefix, geom.unit))
    label = _bipolar_values(labels, a, b, site, lambda row, prefix: _label(row, prefix + "label")) if labels else None
    source = "explicit_bipole"
    if xyz is None:
        p, n = points["positive"].xyz, points["negative"].xyz
        xyz = tuple((x + y) / 2 for x, y in zip(p, n)) if p and n else None
        source = "midpoint" if xyz else "unavailable"
    points["bipole"] = Point(xyz, source, "", label or "")
    return points


def documented_frame(table):
    frame = table.frame.strip()
    if frame.casefold() in MISSING:
        return ""
    if frame.casefold() == "other":
        return f"Other: {table.description}" if table.description.casefold() not in MISSING else ""
    return frame


def atlas_assignment(atlas, point, cache):
    """Query the statistical map lazily, caching both maps and repeated locations."""
    key = (atlas.identifier, atlas.version, atlas.space)
    if (key, point) not in cache:
        import siibra
        if key not in cache:
            cache[key] = siibra.get_map(parcellation=atlas.identifier, space=atlas.space, maptype="statistical")
        rows = cache[key].assign(siibra.PointCloud([point], space=atlas.space))
        assignment = ("", None, "unassigned")
        if rows is not None and not rows.empty:
            scores = rows.loc[np.isfinite(rows["map value"])]
            if not scores.empty:
                score = float(scores["map value"].max())
                winners = {str(getattr(r, "name", None) or r)
                           for r in scores.loc[scores["map value"].eq(score), "region"].dropna()}
                if len(winners) == 1:
                    assignment = (winners.pop(), score, "atlas")
                elif winners:
                    assignment = ("", score, "ambiguous_atlas")
        cache[key, point] = assignment
    return cache[key, point]


def annotate(site, method, geom, labels, cache):
    resolved = site.identity_status == "resolved"
    points = _points(site, geom, labels) if resolved else {}
    frame = documented_frame(geom)
    selected_regions = method.selected_regions

    def assign(point):
        if point.label:
            return point.label, None, "imported"
        if method.atlas and method.label_source != "imported":
            if not frame or frame != (method.atlas.coordinate_frame or method.atlas.space):
                return "", None, "incompatible_frame"
            if point.xyz:
                return atlas_assignment(method.atlas, point.xyz, cache)
        return "", None, "unassigned"

    point = points.get(method.location, Point(None, "unavailable", "", ""))
    label_point = points.get(method.label_rule, point)
    applied_rule = method.label_rule if method.label_rule != "mixed" else "point"
    contact_labels = ["", ""]
    label, score, label_source = assign(label_point) if resolved else ("", None, "ambiguous_identity")
    if resolved and site.negative_contact and method.label_rule == "mixed":
        inside_regions = selected_regions if method.mixed_inside_regions is None else method.mixed_inside_regions
        contacts = [points["positive"], points["negative"]]
        assignments = [assign(p) for p in contacts]
        contact_labels = [assignment[0] for assignment in assignments]
        for i, current in enumerate(assignments):
            inside = method.regions.get(current[0])
            other = method.regions.get(assignments[1-i][0])
            if (inside in inside_regions and other is not None and other not in inside_regions
                    and (not method.require_coordinates or contacts[i].xyz)):
                point = label_point = contacts[i]
                applied_rule = "mixed_contact"
                label, score, label_source = current
                break
    region = method.regions.get(label, "")
    if not resolved:
        coord_status = status = "ambiguous_identity"
    else:
        if point.xyz is None:
            coord_status = "unknown_unit" if geom.path and geom.unit not in {"mm", "cm", "m"} else "missing_coordinates"
        else:
            coord_status = "ok" if frame else "unknown_frame"
        if not label:
            status = label_source
        elif not region:
            status = "unclassified"
        elif region not in selected_regions:
            status = "outside_selection"
        elif method.require_coordinates and coord_status != "ok":
            status = "coordinates_required"
        else:
            status = "selected"
    return dict(site_id=site.site_id, method_id=method.method_id, version=method.version, space=method.space,
                **dict(zip(("x_mm", "y_mm", "z_mm"), point.xyz or (np.nan,) * 3)),
                coordinate_source=point.source, coordinate_status=coord_status, anchor_contact=point.contact,
                coordinate_frame=frame, original_unit=geom.unit, original_frame=geom.frame,
                coordinate_table=geom.path, label_table=labels.path if label_source == "imported" else "",
                atlas_label=label, atlas_score=score, label_source=label_source,
                label_contact=label_point.contact, label_rule=applied_rule,
                positive_label=contact_labels[0], negative_label=contact_labels[1],
                region=region, selected=status == "selected", status=status)
