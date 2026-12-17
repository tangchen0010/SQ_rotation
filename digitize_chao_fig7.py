"""Extract the three laser phase-noise traces from the local Chao et al. PDF.

Run with a Python installation that has PyMuPDF. Figure 7 is on page 8 of
the December 2024 preprint in ../ref, and its traces are PDF vector strokes.
The CSV stores plotted single-sideband levels, in dB rad²/Hz. Dash gaps
remain implicit between adjacent sample frequencies. Neither the separate
noise-floor traces nor estimates outside the measured band are exported.
"""

import csv
from collections import defaultdict
from math import log10
from pathlib import Path
from statistics import linear_regression, mean

import pymupdf


GATE_ERROR = Path(__file__).resolve().parent.parent
SOURCE = GATE_ERROR / "ref" / (
    "Chao 等 - 2024 - Robust High-frequency Laser Phase Noise Suppression "
    "by Adaptive Pound-Drever-Hall Feedforward.pdf"
)
OUTPUT = GATE_ERROR / "data" / "chao_2024_fig7_phase_noise.csv"

# Major ticks on the bottom and left axes, in PyMuPDF points from the page origin.
FREQUENCY_TICKS = (125.023903, 208.25589, 291.57077)
LEVEL_TICKS = (205.129715, 171.265717, 137.380768, 103.516785, 69.631851)
TRACE_CLIP = (91.877571, 52.700752, 291.655823, 213.689209)
TRACE_COLORS = {
    (1.00, 0.50, 0.00): "free_running",
    (0.00, 0.38, 0.77): "feedback",
    (0.78, 0.14, 0.14): "feedback_feedforward",
}


def extract(source):
    frequency_axis = linear_regression(FREQUENCY_TICKS, (5, 6, 7))
    level_axis = linear_regression(LEVEL_TICKS, (-140, -120, -100, -80, -60))
    vertices = {name: set() for name in TRACE_COLORS.values()}
    in_plot = False
    with pymupdf.open(source) as doc:
        for drawing in doc[7].get_drawings(extended=True):
            if drawing["level"] <= 4:
                in_plot = drawing["type"] == "clip" and all(
                    abs(actual - expected) < 0.12
                    for actual, expected in zip(drawing["scissor"], TRACE_CLIP)
                )
            if not in_plot or drawing["type"] != "s" or drawing["color"] is None:
                continue
            color = tuple(round(component, 2) for component in drawing["color"])
            if color in TRACE_COLORS:
                for command, start, end in drawing["items"]:
                    if command != "l":
                        raise ValueError(f"Expected a line segment, got {command!r}")
                    vertices[TRACE_COLORS[color]].update((tuple(start), tuple(end)))

    records = {}
    for name, trace in vertices.items():
        if not trace:
            raise ValueError(f"Figure 7 trace {name} was not found")
        power_at_x = defaultdict(list)
        for x, y in sorted(trace):
            level_db = level_axis.slope * y + level_axis.intercept
            power_at_x[x].append(10 ** (level_db / 10))
        records[name] = [
            (
                10 ** (frequency_axis.slope * x + frequency_axis.intercept),
                10 * log10(mean(powers)),
            )
            for x, powers in power_at_x.items()
        ]
    return records


def main():
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("condition", "offset_frequency_hz", "ssb_phase_noise_db_rad2_per_hz"))
        for name, trace in extract(SOURCE).items():
            writer.writerows((name, f"{frequency:.9g}", f"{level:.5f}") for frequency, level in trace)


if __name__ == "__main__":
    main()
