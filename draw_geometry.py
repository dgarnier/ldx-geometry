import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def filter_geometry(json_file):
    with open(json_file, "r") as f:
        data = json.load(f)

    polygons = data.get("polygons", [])
    top_flange = polygons[3].copy()
    top_flange["points"] = [[x, -y] for x, y in top_flange["points"]]
    filtered_polygons = polygons[0:4] + [top_flange] + polygons[4:7]
    data["polygons"] = filtered_polygons
    # print(filtered_polygons)
    filtered_data = data.copy()
    with open("ldx_vv_shell.json", "w") as f:
        json.dump(filtered_data, f)
    return data


def draw_geometry(
    data,
    show_grid=True,
    figsize=(14, 10),
    color_regions=True,
    skip_non_closed_poly=False,
    min_polyline_vertices=0,
    polygons_only=False,
    label_polygons=False,
):
    """Render 2D geometry from JSON file.

    Args:
        data: parsed (and filtered)JSON data
        show_grid: Show grid lines
        figsize: Figure size tuple
        color_regions: Color polygons with random colors
        skip_non_closed_poly: Skip polylines with closed_poly_context=False
        min_polyline_vertices: Minimum vertices to draw a polyline (0 = no filter)
        polygons_only: Only draw polygons, skip all polylines
        label_polygons: Add numeric labels to polygon centroids
    """

    fig, ax = plt.subplots(figsize=figsize)

    # Generate distinct colors for each polygon
    polygons = data.get("polygons", [])
    n_polys = len(polygons)

    if color_regions and n_polys > 0:
        cmap = plt.get_cmap("tab20") if n_polys <= 20 else plt.get_cmap("hsv")
        colors = [cmap(i / max(n_polys, 1)) for i in range(n_polys)]
        np.random.seed(42)
        np.random.shuffle(colors)

    # Draw polygons
    for idx, poly in enumerate(polygons):
        pts = np.array(poly["points"])
        if len(pts) < 3:
            continue

        if color_regions:
            fill_color = colors[idx]
            alpha = 0.7
            edge_color = "black"
            edge_width = 1.0
        else:
            fore = poly["fill"]["fore_color"]
            if all(c == 65535 for c in fore):
                fill_color = "none"
                alpha = 0
            else:
                fill_color = [c / 65535 for c in fore]
                alpha = 0.3
            edge_color = "black"
            pen_size = poly.get("pen_size", 1)
            edge_width = pen_size * 0.5 if pen_size > 0 else 0.5

        polygon = patches.Polygon(
            pts,
            closed=True,
            facecolor=fill_color,
            edgecolor=edge_color,
            linewidth=edge_width,
            alpha=alpha if fill_color != "none" else 1,
        )
        ax.add_patch(polygon)

        # Add label at centroid if requested
        if label_polygons:
            centroid = pts.mean(axis=0)
            ax.text(
                centroid[0],
                centroid[1],
                str(idx),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="red",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor="red",
                    alpha=0.8,
                ),
            )

    # Draw polylines with filtering
    polylines_drawn = 0
    polylines_skipped = 0

    if not polygons_only:
        for line in data.get("polylines", []):
            pts = np.array(line["points"])

            # Filter by vertex count
            if len(pts) < max(2, min_polyline_vertices):
                polylines_skipped += 1
                continue

            # Skip if NOT in closed_poly_context
            if skip_non_closed_poly and not line.get("closed_poly_context", False):
                polylines_skipped += 1
                continue

            style = line.get("style", {})
            pen_size = style.get("pen_size", 1)
            lw = pen_size * 0.8 if pen_size > 0 else 0.5
            ax.plot(pts[:, 0], pts[:, 1], "k-", linewidth=lw, solid_capstyle="round")
            polylines_drawn += 1

    # Calculate bounds from all geometry to set axis limits properly
    all_points = []
    for line in data.get("polylines", []):
        all_points.extend(line["points"])
    for poly in polygons:
        all_points.extend(poly["points"])

    if all_points:
        all_points = np.array(all_points)
        x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
        y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()

        # Add 5% margin
        x_margin = (x_max - x_min) * 0.05
        y_margin = (y_max - y_min) * 0.05

        ax.set_xlim(x_min - x_margin, x_max + x_margin)
        ax.set_ylim(y_min - y_margin, y_max + y_margin)

    ax.set_aspect("equal", adjustable="box")
    if show_grid:
        ax.grid(True, alpha=0.2, linestyle="--", linewidth=0.5)

    ax.set_xlabel("X (m)", fontsize=10)
    ax.set_ylabel("Y (m)", fontsize=10)

    meta = data.get("metadata", {})
    title = meta.get("description", "Technical Drawing")
    if polygons_only:
        title += f" (Polygons Only - {n_polys} regions)"
    elif color_regions:
        title += f" ({n_polys} regions)"
    ax.set_title(title, fontsize=12)

    if polylines_skipped > 0:
        print(f"Drew {polylines_drawn} polylines, skipped {polylines_skipped}")

    plt.tight_layout()
    return fig, ax


def print_geometry_stats(json_file):
    """Print statistics about the geometry."""
    with open(json_file, "r") as f:
        data = json.load(f)

    print("\n=== Geometry Statistics ===")
    print(f"Total polylines: {len(data['polylines'])}")
    print(f"Total polygons: {len(data['polygons'])}")

    polylines = data["polylines"]
    vertices = [len(line["points"]) for line in polylines]
    closed_context = sum(
        1 for line in polylines if line.get("closed_poly_context", False)
    )

    print(f"\nPolyline details:")
    print(f"  With closed_poly_context=True: {closed_context}")
    print(f"  With closed_poly_context=False: {len(polylines) - closed_context}")
    if vertices:
        print(f"  Min vertices: {min(vertices)}")
        print(f"  Max vertices: {max(vertices)}")
        print(f"  Mean vertices: {np.mean(vertices):.1f}")

    sources = {}
    for poly in data["polygons"]:
        src = poly.get("source", "explicit")
        sources[src] = sources.get(src, 0) + 1

    print("\nPolygons by source:")
    for src, count in sources.items():
        print(f"  {src}: {count}")

    sizes = [len(poly["points"]) for poly in data["polygons"]]
    if sizes:
        print(f"\nPolygon complexity:")
        print(f"  Min vertices: {min(sizes)}")
        print(f"  Max vertices: {max(sizes)}")
        print(f"  Mean vertices: {np.mean(sizes):.1f}")

    all_points = []
    for line in polylines:
        all_points.extend(line["points"])
    for poly in data["polygons"]:
        all_points.extend(poly["points"])

    if all_points:
        all_points = np.array(all_points)
        print(f"\nBounds:")
        print(f"  X: [{all_points[:, 0].min():.4f}, {all_points[:, 0].max():.4f}]")
        print(f"  Y: [{all_points[:, 1].min():.4f}, {all_points[:, 1].max():.4f}]")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Draw 2D geometry from JSON file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python draw_geometry.py                          # Plot with default settings
  python draw_geometry.py -o output.png            # Save to file instead of showing
  python draw_geometry.py --no-color --labels      # Black/white with polygon labels
  python draw_geometry.py --stats                  # Print geometry statistics only
  python draw_geometry.py --polygons-only          # Only draw polygons, skip polylines
  python draw_geometry.py --filter geometry_data.json  # Filter raw geometry and plot
""",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="ldx_vv_shell.json",
        help="Input JSON geometry file (default: ldx_vv_shell.json)",
    )
    parser.add_argument(
        "-o", "--output",
        help="Save plot to file instead of displaying (supports .png, .pdf, .svg)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for saved images (default: 300)",
    )
    parser.add_argument(
        "--filter",
        action="store_true",
        help="Apply filter_geometry to input file (for raw geometry_data.json)",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored regions (use original fill colors)",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Hide grid lines",
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Add numeric labels to polygon centroids",
    )
    parser.add_argument(
        "--polygons-only",
        action="store_true",
        help="Only draw polygons, skip all polylines",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=[14, 10],
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches (default: 14 10)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print geometry statistics and exit",
    )

    args = parser.parse_args()

    if args.stats:
        print_geometry_stats(args.input)
        return

    if args.filter:
        data = filter_geometry(args.input)
    else:
        with open(args.input, "r") as f:
            data = json.load(f)

    fig, ax = draw_geometry(
        data,
        show_grid=not args.no_grid,
        figsize=tuple(args.figsize),
        color_regions=not args.no_color,
        polygons_only=args.polygons_only,
        label_polygons=args.labels,
    )

    if args.output:
        plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
