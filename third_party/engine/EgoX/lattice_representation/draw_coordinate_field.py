#!/usr/bin/env python3
"""Draw a vector cutaway of the local pixel-space coordinate-field representation.

Run with NumPy and Matplotlib; no GPU, camera recordings, or scene assets needed.
The HSV mapping follows lattice.frag. Spacing and radii follow the dedicated
rendering presets in HOW_IT_WORKS.md, with half-cell-offset node centers.

This is an explanatory outside view, not a conditioning-video frame. The
environment is drawn as a finite cutaway shell ONLY to illustrate the map at
infinity. A complete cubical block of the periodic lattice is shown for
legibility, with every rod terminating at a joint and every cell closed.
Concept reference: https://arxiv.org/html/2607.26037v1#S4.SS1.SSS1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Circle
import numpy as np


HERE = Path(__file__).resolve().parent
SPACING = 1.0
NODE_RADIUS = 0.06
ROD_RADIUS = 0.012
EDGE_COLOR = np.array([107, 111, 123]) / 255
JOINT_COLOR = np.array([203, 76, 57]) / 255
INK = "#102955"
MUTED = "#60718A"
NODES_PER_AXIS = 5
SPHERE_WARPS = 72
SPHERE_WEFT_DEG = 5
# Keep the block's screen footprint when changing its density. This display
# shell has no physical radius: the actual environment map is at infinity.
SHELL_RADIUS = 0.9 * (NODES_PER_AXIS - 1) * SPACING


def unit(v):
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


# OpenCV coordinates: X right, Y down, Z forward. An outside viewpoint exposes
# the warm-colored shell and the cool-colored interior, as in the reference.
VIEW = unit([4.4, -2.7, -7.5])
RIGHT = unit(np.cross([0, -1, 0], VIEW))
UP = np.cross(VIEW, RIGHT)
PROJECTION = np.stack([RIGHT, UP], axis=1)
LIGHT = unit([-0.45, -0.8, -0.55])


def project(p):
    return np.asarray(p) @ PROJECTION


def directions(longitude, latitude):
    return np.stack(
        [np.cos(latitude) * np.sin(longitude), -np.sin(latitude),
         np.cos(latitude) * np.cos(longitude)], axis=-1
    )


def environment_color(d):
    """The exact base HSV field from lattice.frag (before grid guides)."""
    longitude = np.arctan2(d[..., 0], d[..., 2])
    latitude = np.arcsin(np.clip(-d[..., 1], -1, 1))
    return hsv_to_rgb(np.stack([
        (longitude / (2 * np.pi) + 0.48) % 1,
        0.52 + 0.22 * np.cos(latitude),
        0.84 + 0.12 * np.sin(latitude),
    ], axis=-1))


def removed_octant(d):
    return (d[..., 0] > 1e-8) & (d[..., 1] < -1e-8) & (d[..., 2] < -1e-8)


def shell(ax, front, zorder):
    # Cell boundaries align with the octant cut. Dense quads give a smooth
    # gradient while preserving actual vector geometry in SVG and PDF exports.
    longitude, latitude = np.meshgrid(
        np.deg2rad(np.arange(-180, 181, 1.5)),
        np.deg2rad(np.arange(-90, 91, 1.5)),
    )
    points = directions(longitude, latitude)
    faces = np.stack([points[:-1, :-1], points[:-1, 1:],
                      points[1:, 1:], points[1:, :-1]], axis=-2).reshape(-1, 4, 3)
    normals = unit(faces.mean(axis=1))
    visible = (normals @ VIEW > 0) if front else (normals @ VIEW <= 0)
    visible &= ~removed_octant(normals)
    faces, normals = faces[visible], normals[visible]
    color = environment_color(normals)
    if front:
        # Gentle illustrative lighting; hue still comes from the real shader.
        diffuse = np.maximum(normals @ LIGHT, 0)
        color = color * (0.86 + 0.14 * diffuse[:, None])
        color = color * 0.84 + 0.16
    else:
        color = color * 0.66 + 0.34
    ax.add_collection(PolyCollection(
        project(faces * SHELL_RADIUS), facecolors=color, edgecolors=color,
        linewidths=0.22, antialiaseds=True, zorder=zorder,
    ))
    shell_guides(ax, front, zorder + 0.1)


def shell_guides(ax, front, zorder):
    lines, widths, colors = [], [], []

    def add_curve(d, major):
        mids = unit((d[:-1] + d[1:]) * 0.5)
        valid = (mids @ VIEW > 0) if front else (mids @ VIEW <= 0)
        valid &= ~removed_octant(mids)
        changes = np.diff(np.r_[False, valid, False].astype(int))
        for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            lines.append(project(d[start:stop + 1] * (SHELL_RADIUS + 0.001)))
            widths.append(1.8 if major else 0.30)
            colors.append((1, 1, 1, 0.42 if front else 0.32))

    latitude = np.linspace(-np.pi / 2, np.pi / 2, 721)
    for lon in np.arange(-180, 180, 360 / SPHERE_WARPS):
        add_curve(directions(np.full_like(latitude, np.deg2rad(lon)), latitude),
                  lon % 90 == 0)
    longitude = np.linspace(-np.pi, np.pi, 1441)
    for lat in np.arange(-90 + SPHERE_WEFT_DEG, 90, SPHERE_WEFT_DEG):
        add_curve(directions(longitude, np.full_like(longitude, np.deg2rad(lat))),
                  lat == 0)
    ax.add_collection(LineCollection(lines, colors=colors, linewidths=widths,
                                     zorder=zorder, capstyle="round"))


def lattice_geometry():
    """Return one complete cubical block, with edges indexed by their two nodes.

    Do not truncate cylinders independently of the nodes: spherical clipping
    creates loose rod ends and incomplete boundary cells in an outside view.
    The actual conditioning renderer still uses its original distance limit.
    """
    indices = np.indices((NODES_PER_AXIS,) * 3).reshape(3, -1).T
    # Keep the shader's half-cell phase for both odd and even block sizes.
    nodes = (indices - NODES_PER_AXIS // 2 + 0.5) * SPACING
    lookup = {tuple(index): n for n, index in enumerate(indices)}
    edges = []
    for n, index in enumerate(indices):
        for axis in range(3):
            neighbor = index.copy()
            neighbor[axis] += 1
            if neighbor[axis] < NODES_PER_AXIS:
                edges.append((n, lookup[tuple(neighbor)]))
    return nodes, np.asarray(edges, dtype=int)


def lattice(ax):
    """Draw complete cells at the shader's metric, half-cell-offset coordinates."""
    nodes, edges = lattice_geometry()
    # Center the outside illustration on the displayed block. This is a view
    # translation only; lattice_geometry() retains the shader's node locations.
    nodes = nodes - nodes.mean(axis=0)
    # Sort the visible sphere cap ahead of rods incident on its center.
    items = [(float(p @ VIEW) + NODE_RADIUS, "node", p) for p in nodes]

    # Every edge joins neighboring nodes. Subdivision affects depth sorting
    # only; the geometry has no dangling cylinders or partially clipped cells.
    for first, second in edges:
        points = np.linspace(nodes[first], nodes[second], 21)
        for p, q in zip(points[:-1], points[1:]):
            items.append((float(((p + q) / 2) @ VIEW), "rod", np.array([p, q])))

    items.sort(key=lambda item: item[0])
    points_per_unit = ax.get_position().width * ax.figure.get_figwidth() * 72 / np.diff(ax.get_xlim())[0]
    rod_segments, rod_colors = [], []

    def flush_rods(zorder):
        # Batch consecutive rods without moving any segment across a node in
        # the depth order. This avoids thousands of individual Line2D artists.
        if rod_segments:
            ax.add_collection(LineCollection(
                np.asarray(rod_segments), colors=np.asarray(rod_colors),
                linewidths=2 * ROD_RADIUS * points_per_unit,
                capstyle="round", zorder=zorder,
            ))
            rod_segments.clear()
            rod_colors.clear()

    extent = np.max(np.abs(nodes @ VIEW))
    for index, (depth, kind, p) in enumerate(items):
        z = 2 + index / len(items)
        # A light depth fade makes the connected layers easier to distinguish.
        fade = 0.26 * np.clip((extent - depth) / (2 * extent), 0, 1)
        if kind == "rod":
            xy = project(p)
            rod_color = EDGE_COLOR * 0.88 * (1 - fade) + fade
            rod_segments.append(xy)
            rod_colors.append(rod_color)
        else:
            flush_rods(z - 1e-6)
            center = project(p)
            # Concentric offset discs approximate a smoothly lit sphere and
            # remain editable vector paths. Radius and center are metric.
            base = JOINT_COLOR * 0.68 * (1 - fade) + fade
            ax.add_patch(Circle(center, NODE_RADIUS, color=base,
                                linewidth=0, zorder=z))
            for layer in range(1, 17):
                fraction = layer / 17
                radius = NODE_RADIUS * (1 - fraction * 0.88)
                shift = NODE_RADIUS * fraction * np.array([-0.29, 0.31])
                c = np.clip(JOINT_COLOR * (0.70 + 0.35 * fraction)
                            + 0.17 * fraction**3, 0, 1)
                c = c * (1 - fade) + fade
                ax.add_patch(Circle(center + shift, radius, facecolor=c,
                                    linewidth=0, zorder=z + layer * 1e-6))
    flush_rods(3)


def cut_rim(ax):
    t = np.linspace(0, np.pi / 2, 500)
    curves = [
        np.stack([np.zeros_like(t), -np.sin(t), -np.cos(t)], axis=-1),
        np.stack([np.sin(t), np.zeros_like(t), -np.cos(t)], axis=-1),
        np.stack([np.sin(t), -np.cos(t), np.zeros_like(t)], axis=-1),
    ]
    for curve in curves:
        p = project(curve * SHELL_RADIUS)
        ax.plot(p[:, 0], p[:, 1], color=(1, 1, 1, 0.9), linewidth=1.0, zorder=5)


def draw_globe(ax):
    ax.set_aspect("equal")
    margin = SHELL_RADIUS * 1.086
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.axis("off")
    shell(ax, front=False, zorder=1)
    lattice(ax)
    shell(ax, front=True, zorder=4)
    cut_rim(ax)


def save_variants(fig, output, name, dpi, transparent=False):
    for extension in ("png", "svg", "pdf"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, transparent=transparent,
                    facecolor="none" if transparent else "white",
                    metadata={"Creator": "EgoX draw_coordinate_field.py"})
        print(path)


def save_complete_lattice(output, dpi):
    """Show all outer faces without the cutaway shell obscuring connections."""
    fig = plt.figure(figsize=(6.4, 6.7))
    ax = fig.add_axes([0.02, 0.12, 0.96, 0.85])
    ax.set_aspect("equal")
    nodes, _ = lattice_geometry()
    nodes = nodes - nodes.mean(axis=0)
    limit = np.max(np.abs(project(nodes))) + 0.25
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.axis("off")
    lattice(ax)
    fig.text(0.5, 0.078, "Complete 3D lattice", color=INK, ha="center",
             weight="bold", fontsize=18)
    count = NODES_PER_AXIS
    fig.text(0.5, 0.039,
             f"{count} × {count} × {count} joints · {(count - 1)**3} complete cubic cells", color=MUTED,
             ha="center", fontsize=11)
    save_variants(fig, output, "complete_lattice", dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "sparser_lattice")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "savefig.pad_inches": 0})

    fig = plt.figure(figsize=(6.4, 7.1))
    ax = fig.add_axes([0.025, 0.12, 0.95, 0.856])
    draw_globe(ax)
    fig.text(0.5, 0.082, "Pixel-space Coordinate Field", ha="center",
             color=INK, weight="bold", fontsize=18)
    fig.text(0.5, 0.045, "(camera space)", ha="center", color=INK, fontsize=15)
    save_variants(fig, args.output, "pixel_space_coordinate_field", args.dpi)
    plt.close(fig)

    fig = plt.figure(figsize=(6.4, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    draw_globe(ax)
    save_variants(fig, args.output, "pixel_space_coordinate_field_transparent", args.dpi,
                  transparent=True)
    plt.close(fig)

    fig = plt.figure(figsize=(11, 6.5))
    ax = fig.add_axes([0.015, 0.09, 0.57, 0.85])
    draw_globe(ax)
    fig.text(0.61, 0.84, "Pixel-space\nCoordinate Field", color=INK,
             fontsize=24, weight="bold", linespacing=1.15)
    fig.text(0.61, 0.69, "Fixed to the first camera frame", color=MUTED, fontsize=12)
    fig.text(0.61, 0.59, "Directional environment", color=INK, weight="bold", fontsize=14)
    fig.text(0.61, 0.51, "Color + 5° angular guides\nOrientation cues • map at infinity",
             color=MUTED, fontsize=11, linespacing=1.6)
    fig.text(0.61, 0.39, "Metric 3D lattice", color=INK, weight="bold", fontsize=14)
    fig.text(0.61, 0.285, "1 m spacing • gray rods • red joints\nTranslation / parallax cues\nRod radius 1.2 cm · joint radius 6 cm",
             color=MUTED, fontsize=11, linespacing=1.6)
    fig.text(0.61, 0.16, "Rendered through each frame’s camera\nto produce pixel-aligned RGB conditioning.",
             color=INK, fontsize=10.5, linespacing=1.6)
    fig.text(0.04, 0.045, "Schematic: a complete block of the repeating lattice; the finite shell illustrates an environment at infinity.",
             color=MUTED, fontsize=9)
    save_variants(fig, args.output, "pixel_space_coordinate_field_annotated", args.dpi)
    plt.close(fig)

    metadata = {
        "kind": "explanatory_cutaway_not_a_conditioning_frame",
        "reference": "https://arxiv.org/html/2607.26037v1#S4.SS1.SSS1",
        "implementation": ["../lattice.frag", "../HOW_IT_WORKS.md"],
        "coordinate_system": "OpenCV; fixed first-camera reference; X right, Y down, Z forward",
        "node_centers": "spacing * (i + 0.5, j + 0.5, k + 0.5)",
        "spacing_m": SPACING, "rod_radius_m": ROD_RADIUS,
        "node_radius_m": NODE_RADIUS, "edge_rgb": [107, 111, 123],
        "joint_rgb": [203, 76, 57], "sphere_meridians": SPHERE_WARPS,
        "latitude_interval_degrees": SPHERE_WEFT_DEG, "major_guide_width_multiplier": 6,
        "environment": "HSV base color from lattice.frag, with illustrative lighting",
        "schematic_shell_radius": SHELL_RADIUS,
        "schematic_display_center_m": lattice_geometry()[0].mean(axis=0).tolist(),
        "displayed_lattice": "Complete cubical block; all rods connect adjacent nodes; no geometric clipping",
        "nodes_per_axis": NODES_PER_AXIS,
        "node_count": NODES_PER_AXIS**3,
        "edge_count": 3 * (NODES_PER_AXIS - 1) * NODES_PER_AXIS**2,
        "complete_cell_count": (NODES_PER_AXIS - 1)**3,
        "clarification": "The shell has no physical radius. The block is an illustrative finite subset of the infinite lattice, not a visualization of the renderer's per-ray draw-distance limit.",
    }
    (args.output / "coordinate_field_figure_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n")
    save_complete_lattice(args.output, args.dpi)


if __name__ == "__main__":
    main()
