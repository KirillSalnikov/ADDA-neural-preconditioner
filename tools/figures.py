"""Generate the README graphics and optional print copy directly from solver data."""

import argparse
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from npw.case import ROOT
from npw.geometry import adda_positions

from .verify_results import cases, panel

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "svg.hashsalt": "npw-unet",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.pad_inches": 0,
    }
)
INK, SUB, LINE = "#102a43", "#456078", "#cddae3"
GOOD, BAD, BLUE = "#006c63", "#ac3f23", "#2356b4"
PALE, SKY, MINT = "#f3f7fa", "#e9f1ff", "#dcf6ef"
NIGHT = "#081f34"
W = 1100
ASSETS = ROOT / "docs/assets"


def sheet(h, background="white"):
    fig = plt.figure(figsize=(W / 100, h / 100), facecolor=background, dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, t, pt=12, color=INK, bold=False, align="left", **options):
    ax.text(
        x,
        y,
        t,
        fontsize=pt,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=align,
        va="center",
        **options,
    )


def rule(ax, x, y, r, t, color=LINE, lw=1, **kwargs):
    ax.plot([x, r], [y, t], color=color, lw=lw, solid_capstyle="round", **kwargs)


def arrow(ax, x, y, r, t, color=SUB):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (r, t),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.35,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def title(ax, cap, main, sub):
    text(ax, 40, 30, cap, 10, GOOD, True)
    text(ax, 39, 71, main, 22, INK, True)
    text(ax, 40, 109, sub, 12, SUB)


def banner():
    """Render the actual lattice of the small hexagonal prism, viewed obliquely."""
    fig, a = sheet(328, NIGHT)
    for k in range(24):
        x = np.linspace(513, 1150, 400)
        s = (k - 11.5) / 11.5
        y = (
            164.0
            + s * 57.0
            + np.sin((x - 486) / 47.0 - s * 0.7) * (18.0 + 6.0 * s)
            + 0.00085 * s * (x - 840) ** 2
        )
        a.plot(x, y, color="#1f6286", lw=0.8, alpha=0.27 + 0.4 * (1 - abs(s)), zorder=1)
    fade = np.zeros((1, 256, 4))
    fade[:, :, :3] = to_rgb(NIGHT)
    fade[:, :, 3] = np.linspace(1.0, 0.0, 256)
    a.imshow(fade, extent=(510, 673, 328, 0), aspect="auto", zorder=2)
    sites, box = adda_positions("prism", (6, 1.0), 16)
    # Orthogonal camera, with the dipoles and the incident-field motif kept separate.
    x, y, z = (sites - (np.array(box) - 1) / 2).T
    phi, theta = np.radians([29, 26])
    u = x * np.cos(phi) - y * np.sin(phi)
    v = x * np.sin(phi) + y * np.cos(phi)
    depth = v * np.cos(theta) + z * np.sin(theta)
    sx, sy = 833 + u * 12, 154 + (v * np.sin(theta) - z * np.cos(theta)) * 12
    order = np.argsort(depth)
    colours = LinearSegmentedColormap.from_list(
        "prism", ["#15395a", "#285a8a", "#4a99cd", "#63e1dd", "#f3fddd"]
    )
    shade = 0.09 + 0.6 * (depth - depth.min()) / np.ptp(depth) + 0.28 * (sites[:, 2] == box[2] - 1)
    a.scatter(
        sx[order],
        sy[order],
        s=27,
        c=colours(shade[order]),
        edgecolors=NIGHT,
        linewidths=0.39,
        zorder=3,
        rasterized=True,
    )
    rule(a, 46, 54, 78, 54, "#68e2cb", 2.4)
    text(a, 91, 54, "ADDA     /     DIELECTRIC SCATTERING", 11.6, "#82e9d8", True)
    text(a, 42, 128, "NPW + U-Net", 43, "#f7fbff", True)
    text(a, 46, 191, "A neural preconditioner for the", 18, "#c0d8ec")
    text(a, 46, 225, "discrete dipole approximation", 18, "#c0d8ec")
    text(
        a,
        46,
        286,
        "NATIVE SOLVER     /     MODEL WEIGHTS     /     BENCHMARKS",
        10,
        "#86add0",
        True,
    )
    text(a, 1060, 302, f"{len(sites):,} dipoles   ·   g = 16", 10.5, "#a6cfe6", False, "right")
    return fig


def cube(a, x, y, w, h, depth, label, fill):
    """Schematic feature volume. Widths encode levels, labels give exact channel counts."""
    dx, dy = depth, -depth * 0.62
    u, v = x - w / 2, y - h / 2
    for polygon, amount in [
        ([(u, v), (u + dx, v + dy), (u + w + dx, v + dy), (u + w, v)], 0.48),
        ([(u + w, v), (u + w + dx, v + dy), (u + w + dx, v + h + dy), (u + w, v + h)], 0.23),
    ]:
        rgb = np.asarray(to_rgb(fill))
        a.add_patch(Polygon(polygon, closed=True, facecolor=rgb + (1 - rgb) * amount))
    a.add_patch(Rectangle((u, v), w, h, facecolor=fill))
    text(a, x, y, label, 13, "white", True, "center")


def module(a, x, y, w, label, subtitle, fill=SKY, color=BLUE):
    a.add_patch(Rectangle((x, y), w, 66, facecolor=fill))
    text(a, x + w / 2, y + 22, label, 12, color, True, "center")
    text(a, x + w / 2, y + 46, subtitle, 10.6, INK, False, "center")


def architecture():
    fig, a = sheet(720)
    title(
        a,
        "MODEL    /    PREPARATION",
        "From a voxel grid to two local matrices",
        "The network runs once per distinct transformed mask. Both polarizations reuse its output.",
    )
    rule(a, 40, 137, 1060, 137)
    text(a, 40, 175, "Input maps", 13, INK, True)
    text(a, 40, 207, "3  geometry", 11.5, SUB)
    text(a, 40, 233, "6  material", 11.5, SUB)
    text(a, 61, 254, "and NPW", 11.5, SUB)
    arrow(a, 160, 218, 200, 218)
    for x, y, w, h, d, label, color in [
        (230, 218, 54, 78, 11, "24", BLUE),
        (336, 311, 58, 58, 15, "48", BLUE),
        (453, 390, 68, 43, 20, "96", "#233d79"),
        (579, 311, 58, 58, 15, "48", GOOD),
        (688, 218, 54, 78, 11, "24", GOOD),
    ]:
        cube(a, x, y, w, h, d, label, color)
    arrow(a, 270, 249, 303, 282)
    arrow(a, 384, 332, 415, 368)
    arrow(a, 510, 367, 548, 337)
    arrow(a, 630, 278, 663, 253)
    for left, right, y in [(274, 655, 213), (388, 545, 305)]:
        a.plot([left, right - 6], [y, y], ls=(0, (4, 4)), color="#94a9bb", lw=1.2)
        arrow(a, right - 8, y, right, y)
        text(a, (left + right) / 2, y - 14, "skip", 10.5, SUB, False, "center")
    text(a, 288, 399, "Encode", 11.5, BLUE, True, "center")
    text(a, 631, 399, "Decode", 11.5, GOOD, True, "center")
    arrow(a, 733, 218, 777, 218)
    module(a, 782, 181, 278, "31 output channels", "15 complex values + 1 logit")
    arrow(a, 921, 250, 921, 272)
    module(a, 782, 275, 278, "Symmetry average", "Return maps to dipole order")
    arrow(a, 921, 345, 921, 370)
    module(a, 782, 374, 278, "D  and  S", "Full and symmetric 3 × 3 blocks", MINT, GOOD)
    text(a, 40, 475, "24 descriptors", 12, INK, True)
    arrow(a, 187, 475, 219, 475)
    text(a, 231, 475, "12 matrix controls", 11.5, GOOD, True)
    text(a, 443, 475, "+", 14, SUB, True)
    text(a, 475, 475, "12 surface controls", 11.5, GOOD, True)
    rule(a, 670, 475, 849, 475, GOOD, 1.4)
    arrow(a, 849, 475, 849, 443, GOOD)
    rule(a, 40, 507, 1060, 507)
    text(a, 40, 535, "NATIVE ADDA    /    EACH PRECONDITIONER APPLICATION", 10, GOOD, True)
    text(a, 44, 602, r"$r$", 20, INK, True)
    arrow(a, 71, 604, 128, 604)
    module(a, 134, 571, 140, r"$I+D$", "local", MINT, GOOD)
    arrow(a, 279, 604, 331, 604)
    module(a, 337, 571, 261, r"$M_{\mathrm{NPW}}$", "FFT · 3 × 3 product · inverse FFT")
    arrow(a, 603, 604, 655, 604)
    module(a, 661, 571, 140, r"$(I+D)^{\mathsf{T}}$", "local", MINT, GOOD)
    arrow(a, 806, 604, 896, 604)
    a.add_patch(plt.Circle((919, 604), 18, facecolor=INK))
    text(a, 919, 602, "+", 18, "white", False, "center")
    arrow(a, 942, 604, 1016, 604)
    text(a, 1036, 602, r"$z$", 20, INK)
    rule(a, 99, 604, 99, 676)
    rule(a, 99, 676, 420, 676)
    text(a, 468, 675, r"$S\,r$", 15, GOOD, True, "center")
    rule(a, 515, 676, 919, 676)
    arrow(a, 919, 676, 919, 626)
    return fig


def shape(c):
    return f"Prism ({int(c.params[0])})" if c.shape == "prism" else c.shape.capitalize()


def comparison():
    summary = panel("main")
    inputs = cases("main")
    data = sorted(
        ((inputs[r["case"]], r) for r in summary["cases"]), key=lambda x: (x[0].n, x[0].grid)
    )
    fig, a = sheet(850)
    title(
        a,
        "ADDA    /    17 HELD-OUT PARTICLES",
        f"The neural correction reduces time in {summary['speed_wins']} of {len(data)} cases",
        "Times include block preparation with the model in memory. A ratio above 1× favours the neural correction.",
    )
    for col, name, align in [
        (40, "Particle", "left"),
        (191, "n", "center"),
        (268, "Grid", "center"),
        (335, "DPL", "center"),
        (490, "Time ratio", "left"),
        (840, "NPW (s)", "right"),
        (955, "+ Net (s)", "right"),
        (1060, "Ratio", "right"),
    ]:
        text(a, col, 157, name, 11.3, INK, True, align)
    rule(a, 40, 179, 1060, 179)

    def x(v):
        return 446 + (v - 1) * 542

    for i in range(len(data)):
        if i % 2 == 0:
            a.add_patch(Rectangle((30, 186 + i * 32), 1040, 32, facecolor=PALE))
    for value in (1.0, 1.2, 1.4):
        rule(a, x(value), 188, x(value), 729, SUB if value == 1 else LINE, 0.95)
        text(a, x(value), 750, f"{value:.1f}×", 10, SUB, False, "center")
    for j, (c, r) in enumerate(data):
        y = 202 + j * 32
        v = r["speed"]
        colour = GOOD if v >= 1 else BAD
        text(a, 40, y, shape(c), 11.3)
        text(a, 191, y, f"{c.n:g}", 11.3, INK, False, "center")
        text(a, 268, y, str(c.grid), 11.3, INK, False, "center")
        text(a, 335, y, f"{c.dpl:g}", 11.3, INK, False, "center")
        rule(a, x(1.0), y, x(v), y, colour, 2.4)
        a.scatter(x(v), y, c=colour, s=41, marker="o" if v >= 1 else "D", zorder=4)
        for k, pos in [("base_s", 840), ("new_s", 955)]:
            text(a, pos, y, f"{r[k]:.3f}", 11.3, INK, False, "right")
        text(a, 1060, y, f"{v:.2f}×", 11.3, colour, True, "right")
    rule(a, 40, 775, 1060, 775)
    text(
        a,
        40,
        803,
        f"Total of case medians    {summary['base_s']:.2f} s  →  {summary['new_s']:.2f} s",
        13,
        INK,
        True,
    )
    text(a, 1060, 803, f"Geometric mean   {summary['speed_geomean']:.3f}×", 13, GOOD, True, "right")
    text(
        a,
        40,
        831,
        "Three runs per arm and particle. Prism numbers give the number of sides.",
        10.2,
        SUB,
    )
    return fig


def ablation():
    from .verify_results import check_controls

    work, _ = check_controls()
    items = [
        ("npw", "Analytical NPW"),
        ("unet", "U-Net only"),
        ("unet_surface", "U-Net + surface"),
        ("unet_calibration", "U-Net + calibration"),
        ("full", "Full model"),
        ("without_maps", "Spatial outputs set to zero"),
        ("D_only", "D only"),
        ("S_only", "S only"),
    ]
    fig, a = sheet(665)
    title(
        a,
        "COMPONENT CHECK    /    FIXED FFT PLANS",
        "Which components reduce the iteration count?",
        "Sum over 17 particles and both polarizations. Lower is better. Each row uses the same analytical kernel.",
    )
    total = work["npw"]

    def x(v):
        return 310 + v * 545 / 14500

    for tick in (0, 4000, 8000, 12000):
        rule(a, x(tick), 179, x(tick), 402, zorder=0)
        rule(a, x(tick), 462, x(tick), 585, zorder=0)
        text(a, x(tick), 155, f"{tick:,}", 10.6, SUB, False, "center")
    text(a, 953, 155, "Iterations", 11, INK, True, "right")
    text(a, 1060, 155, "Saved", 11, INK, True, "right")
    for i, (name, label) in enumerate(items):
        y = 198 + i * 47 + (39 if i >= 5 else 0)
        colour = GOOD if name == "full" else SUB if i in (0, 5, 6, 7) else BLUE
        count = work[name]
        text(a, 40, y, label, 11.5, INK, name == "full")
        a.add_patch(Rectangle((x(0), y - 11), x(count) - x(0), 22, facecolor=colour))
        text(a, 953, y, f"{count:,}", 11.5, INK, name == "full", "right")
        saved = (1 - count / total) * 100
        text(
            a,
            1060,
            y,
            f"{saved:.1f}%" if name != "npw" else "—",
            11.5,
            BAD if saved < 0 else GOOD,
            name == "full",
            "right",
        )
    rule(a, 40, 418, 1060, 418)
    text(a, 40, 449, "Removal tests on the fitted model", 11, SUB, True)
    rule(a, 40, 602, 1060, 602)
    text(
        a,
        40,
        632,
        "These interventions share the same fitted parameters. The reductions cannot be added together.",
        11,
        SUB,
    )
    return fig


def heatmap(dpl):
    name = f"prism{dpl}"
    inputs = cases(name)
    grid = sorted(set(c.grid for c in inputs.values()))
    indices = sorted(set(c.n for c in inputs.values()), reverse=True)
    data = {(inputs[r["case"]].n, inputs[r["case"]].grid): r for r in panel(name)["cases"]}
    fig, a = sheet(658)
    title(
        a,
        f"ADDA    /    HEXAGONAL PRISM    /    DPL {dpl}",
        "Neural gain by grid size and refractive index",
        "Each cell divides the analytical NPW result by the neural result. Two runs per arm, both polarizations.",
    )
    palette = LinearSegmentedColormap.from_list(
        "gain", [BAD, "#f1af8f", "#faf9f4", "#afe1d5", GOOD], N=257
    )

    def colour(v):
        scaled = 0.5 + 0.5 * math.log(v) / math.log(1.6)
        return palette(float(np.clip(scaled, 0, 1)))

    def ink(rgb):
        q = np.array(rgb[:3])
        lum = np.dot(
            np.where(q <= 0.04045, q / 12.92, ((q + 0.055) / 1.055) ** 2.4),
            [0.2126, 0.7152, 0.0722],
        )
        # Choose text with a contrast ratio above 4.5:1 even at mid-scale.
        return INK if lum > 0.28 else ("black" if lum > 0.18 else "white")

    for left, label, key in [
        (93, "Time including preparation", "speed"),
        (619, "Iteration count", "it_ratio"),
    ]:
        text(a, left + 216, 166, label, 14, INK, True, "center")
        text(a, left - 18, 206, "n", 11.7, SUB, True, "right")
        for j, g in enumerate(grid):
            text(a, left + j * 72 + 35, 206, str(g), 11.5, SUB, True, "center")
        for i, n in enumerate(indices):
            y = 227 + i * 49
            text(a, left - 18, y + 23.5, f"{n:.1f}", 11.3, SUB, True, "right")
            for j, g in enumerate(grid):
                x = left + j * 72
                v = data[n, g][key]
                col = colour(v)
                a.add_patch(Rectangle((x, y), 70, 47, facecolor=col))
                text(a, x + 35, y + 23.5, f"{v:.2f}", 11.7, ink(col), True, "center")
        text(a, left + 216, 546, "Grid size g", 11, SUB, False, "center")
    text(a, 350, 582, "slower", 11, BAD, True, "right")
    text(a, 751, 582, "faster", 11, GOOD, True)
    a.imshow(
        np.linspace(0, 1, 512)[None, :], cmap=palette, aspect="auto", extent=(370, 730, 590, 573)
    )
    for val in (1 / 1.6, 0.8, 1.0, 1.25, 1.6):
        xx = 550 + 180 * math.log(val) / math.log(1.6)
        text(a, xx, 606, f"{val:g}×", 9.7, SUB, False, "center")
    text(
        a,
        550,
        638,
        "Descriptive sweep over six masks. Colour limits are shared. Cell labels show the measured ratios.",
        10.8,
        SUB,
        False,
        "center",
    )
    return fig


def scaling():
    """Keep the original sweep and the separate pinned extension distinguishable."""
    data = {}
    for label in ("prism30", "scaling"):
        inputs = cases(label)
        for r in panel(label)["cases"]:
            c = inputs[r["case"]]
            if c.n != 3:
                continue
            if c.grid in data or c.dpl != 30 or c.params != (6, 1):
                raise ValueError(f"unmatched scale point {c.key}")
            data[c.grid] = r
    sizes = sorted(data)
    fig, a = sheet(670)
    title(
        a,
        "NATIVE ADDA    /    HEXAGONAL PRISM    /    n = 3    /    DPL 30",
        "Time to solve both polarizations as the grid grows",
        "Seconds on a logarithmic scale. The neural total includes the block setup shown separately in the table.",
    )
    baseline = np.array([data[g]["base_s"] for g in sizes])
    corrected = np.array([data[g]["new_s"] for g in sizes])
    top, bottom = 205, 549

    def x(g):
        return 94 + 481 * (g - sizes[0]) / (sizes[-1] - sizes[0])

    lower = min(0.3, min(baseline.min(), corrected.min()) * 0.88)
    ticks = [0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    ceiling = 1.08 * max(baseline.max(), corrected.max())
    upper = next((v for v in ticks if v >= ceiling), ceiling)

    def y(v):
        return bottom - (bottom - top) * np.log(v / lower) / math.log(upper / lower)

    text(a, 43, 160, "Time, s", 12, INK, True)
    for v in ticks:
        if lower <= v <= upper:
            rule(a, 83, y(v), 592, y(v), LINE, 0.8)
            text(a, 71, y(v), f"{v:g}", 10.6, SUB, False, "right")
    last_label = -math.inf
    for g in sizes:
        rule(a, x(g), bottom + 3, x(g), bottom + 8, SUB, 0.75)
        if x(g) - last_label > 23 or g == sizes[-1]:
            text(a, x(g), 574, str(g), 10.4, SUB, False, "center")
            last_label = x(g)
    text(a, 336, 605, "Grid size g", 11, SUB, False, "center")
    for col, values, marker, left, label in [
        (BLUE, baseline, "s", 170, "NPW"),
        (GOOD, corrected, "o", 315, "NPW + U-Net"),
    ]:
        style = "-" if col == GOOD else "--"
        rule(a, left, 160, left + 34, 160, col, 2.1, linestyle=style)
        a.scatter(left + 17, 160, s=43, marker=marker, color=col, zorder=4)
        text(a, left + 44, 160, label, 11.3, col, True)
        # A visible gap separates the OS-scheduled and CPU-pinned trials.
        for group in (np.array(sizes) <= 36, np.array(sizes) >= 40):
            xs = np.array([x(g) for g in sizes])[group]
            a.plot(
                xs,
                y(values[group]),
                color=col,
                linewidth=2,
                marker=marker,
                markersize=6,
                markeredgewidth=0,
                linestyle=style,
                zorder=3,
            )
    rule(a, x(38), top, x(38), bottom, SUB, 0.8, linestyle=":")
    headers = [("g", 661), ("NPW", 756), ("+ Net", 857), ("Setup", 957), ("Speedup", 1059)]
    for label, xx in headers:
        text(a, xx, 160, label, 11.1, INK, True, "right")
    step = (bottom + 29 - top) / len(sizes)
    for i, g in enumerate(sizes):
        v = data[g]
        yy = top + i * step
        if i % 2 == 0:
            a.add_patch(Rectangle((623, yy - step / 2), 445, step, facecolor=PALE))
        if g == 40:
            rule(a, 623, yy - step / 2, 1068, yy - step / 2, SUB, 0.9, linestyle=":")
        numbers = [
            g,
            f"{v['base_s']:.3f}",
            f"{v['new_s']:.3f}",
            f"{v['prep_s']:.3f}",
            f"{v['speed']:.2f}×",
        ]
        for j, (value, (_, xx)) in enumerate(zip(numbers, headers, strict=True)):
            color = (GOOD if v["speed"] > 1 else BAD) if j == 4 else INK
            text(a, xx, yy, str(value), 11.1, color, j in (0, 4), "right")
    rule(a, 40, 625, 1060, 625)
    text(
        a,
        40,
        648,
        "Two trials per arm. The dotted lines separate the original sweep from the CPU-pinned extension at g = 40.",
        10.7,
        SUB,
    )
    return fig


def render(folder=ASSETS, pdf=None):
    outputs = {
        "cover": banner,
        "architecture": architecture,
        "cases": comparison,
        "components": ablation,
        "prism30": lambda: heatmap(30),
        "prism15": lambda: heatmap(15),
        "scaling": scaling,
    }
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if pdf is not None:
        Path(pdf).parent.mkdir(exist_ok=True, parents=True)
    from contextlib import nullcontext

    info = dict(Title="ADDA | NPW + U-Net", CreationDate=None, ModDate=None)
    with PdfPages(pdf, metadata=info) if pdf else nullcontext() as pages:
        for name, make in outputs.items():
            f = make()
            if name == "cover":
                f.savefig(
                    folder / (name + ".png"), dpi=220, metadata={"Software": "ADDA NPW + U-Net"}
                )
            else:
                svg = folder / (name + ".svg")
                f.savefig(svg, metadata={"Date": None, "Creator": "ADDA NPW + U-Net"})
                # Matplotlib leaves blanks at the end of multi-line SVG path coordinates.
                svg.write_text(
                    "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
                )
            if pages is not None and name != "cover":
                pages.savefig(f)
            plt.close(f)
            print("Generated", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ASSETS)
    p.add_argument("--pdf", type=Path, help="also write a multipage print copy")
    args = p.parse_args()
    render(args.out, args.pdf)
