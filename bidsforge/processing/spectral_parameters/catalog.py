"""Definitions shared by peak attribution and version 1 measure catalogues."""


def peak_bands(bands):
    ordered = sorted(bands, key=lambda band: band["fmin_hz"])
    contiguous = len(ordered) > 1 and all(
        a["fmax_hz"] == b["fmin_hz"] for a, b in zip(ordered, ordered[1:])
    )
    return {
        "periodic_peak_height_" + band["name"]: {
            "fmin_hz": band["fmin_hz"], "fmax_hz": band["fmax_hz"],
            "closed": "both" if contiguous and i == len(ordered) - 1 else "left",
        } for i, band in enumerate(ordered)
    }


def spectral_measure_definition(name, definition):
    """Keep fit settings and only the peak attribution that affects this scalar."""
    settings = definition["fit"]
    if "bands" not in settings:
        return definition
    fit = {k: v for k, v in settings.items() if k not in {"bands", "band_edges"}}
    result = dict(definition, fit=fit)
    if name.startswith("periodic_peak_height_"):
        result["band"] = peak_bands(settings["bands"])[name]
    return result
