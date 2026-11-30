"""Build the README overview from the exported flamenco example (no GPU needed).

Run from any directory with Python, NumPy, Pillow and Matplotlib installed:
    python docs/generate_rfds_overview.py
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "flamenco"
OUTPUT = ROOT / "docs" / "flamenco-rfds-overview"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "svg.fonttype": "none",
        "svg.image_inline": True,
        "image.composite_image": False,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(16, 5.6), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1600), ylim=(560, 0))
    ax.set_axis_off()

    def panel(x, y, w, h, color, border=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=22",
            facecolor=color, edgecolor="#252525" if border else "none",
            linewidth=0.7, zorder=0,
        ))

    def label(x, y, text, size=17, **kwargs):
        ax.text(x, y, text, fontsize=size, ha="center", va="center",
                color="#222222", linespacing=1.25, **kwargs)

    def arrow(points):
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color="#161616", lw=1.7,
                    solid_joinstyle="miter", zorder=5)
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=21,
            linewidth=1.7, color="#161616", shrinkA=0, shrinkB=0, zorder=5,
        ))

    def bitmap(name, x, y, side, frame=False):
        with Image.open(EXAMPLE / name) as image:
            ax.imshow(image.copy(), extent=(x, x + side, y + side, y), zorder=2)
        if frame:
            ax.add_patch(Rectangle((x, y), side, side, fill=False,
                                   edgecolor="#222222", lw=0.8, zorder=3))

    panel(25, 35, 160, 180, "#fcf9e1", border=True)
    panel(215, 35, 420, 230, "#b2de78")
    panel(25, 290, 440, 210, "#fcf9e1", border=True)
    panel(665, 35, 290, 300, "#e7e6f5")
    panel(665, 360, 290, 140, "#f3dadd")
    panel(985, 180, 160, 260, "#e7e6f5")

    label(105, 103, "Optimizable\nLaplacian\nweights")
    label(105, 178, r"$\theta$", 33)
    label(320, 113, "Differentiable\ntile\nrepresentation")
    label(320, 226, r"$V^\theta$", 31)

    # Preserve the optimized mesh's exact vertices and connectivity. Boundary
    # colors identify its four sides using the exported texture coordinates.
    vertices, uv, faces = [], [], []
    for line in (EXAMPLE / "final_mesh.obj").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(v) for v in fields[1:3]])
        elif fields[0] == "vt":
            uv.append([float(v) for v in fields[1:3]])
        elif fields[0] == "f":
            faces.append([int(v.split("/")[0]) - 1 for v in fields[1:]])
    vertices = np.array(vertices)
    uv = np.array(uv)
    faces = np.array(faces)
    span = np.ptp(vertices, axis=0)
    centered = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    points = centered * (205 / span.max())
    points[:, 0] += 522
    points[:, 1] = 150 - points[:, 1]
    edges = Counter(tuple(sorted((int(a), int(b)))) for face in faces
                    for a, b in zip(face, np.roll(face, -1)))
    segments = np.array([[points[a], points[b]] for a, b in edges])
    ax.add_collection(LineCollection(segments, colors="#171717",
                                     linewidths=0.25, zorder=2))
    for (a, b), count in edges.items():
        if count != 1:
            continue
        midpoint = (uv[a] + uv[b]) / 2
        side = np.argmin([midpoint[0], 1 - midpoint[0],
                          midpoint[1], 1 - midpoint[1]])
        color = ["#e65b82", "#29a582", "#5277cf", "#c99831"][side]
        ax.plot(points[[a, b], 0], points[[a, b], 1],
                color=color, lw=1.8, zorder=3)

    label(132, 365, "Optimizable\ntexture\nimage")
    label(201, 464, r"$\mathcal{I}$", 31)
    bitmap("material_0.png", 250, 305, 180, frame=True)

    label(810, 77, "Differentiable rendering\nof the tile", 16)
    bitmap("final_mesh.png", 705, 120, 212)
    label(685, 307, r"$\mathcal{R}$", 29)

    label(810, 405, "“Flamenco dancer”", 19, style="italic")
    label(810, 472, "User-given text prompt", 16)
    label(1065, 310, "Loss via\nRectified Flow\nDistillation\nSampling\n(RFDS)", 15)

    arrow([(132, 178), (215, 178)])
    arrow([(635, 150), (665, 150)])
    arrow([(455, 390), (565, 390), (565, 280), (665, 280)])
    arrow([(955, 225), (985, 225)])
    arrow([(955, 405), (985, 405)])
    label(585, 531, "(a) Optimization pipeline", 17)

    ax.plot([1165, 1165], [30, 540], color="#333333", lw=0.7)
    bitmap("tile_5.png", 1195, 35, 375, frame=True)
    label(1382, 470, "(b) Post-optimization rendering of\ncolored copies of the tile", 16)

    metadata = {"Title": "Generative Escher Meshes with RFDS",
                "Creator": "docs/generate_rfds_overview.py"}
    fig.savefig(OUTPUT.with_suffix(".svg"), metadata=metadata)
    fig.savefig(OUTPUT.with_suffix(".pdf"), metadata=metadata)
    fig.savefig(OUTPUT.with_suffix(".jpg"), dpi=180,
                pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"Saved {OUTPUT}.{{svg,pdf,jpg}}")


if __name__ == "__main__":
    main()
