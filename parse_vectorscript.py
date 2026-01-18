import re
import json
import numpy as np
from scipy.spatial import distance_matrix


def parse_vectorworks_script(filename):
    """Parse VectorWorks script file and extract geometry."""

    with open(filename, "r") as f:
        content = f.read()

    # Current state
    current_pen_size = 1
    current_fill_pat = 1
    current_pen_fore = [0, 0, 0]
    current_fill_fore = [0, 0, 0]
    in_closed_poly = False

    polylines = []
    polygons = []
    current_path = []
    current_pos = None

    # Split into lines and process
    lines = content.split(";")

    for line in lines:
        line = line.strip()

        # OpenPoly
        if "OpenPoly" in line:
            in_closed_poly = False
            continue

        # ClosePoly
        if "ClosePoly" in line:
            in_closed_poly = True
            continue

        # PenSize
        match = re.match(r"PenSize\((\d+)\)", line)
        if match:
            current_pen_size = int(match.group(1))
            continue

        # FillPat
        match = re.match(r"FillPat\((\d+)\)", line)
        if match:
            current_fill_pat = int(match.group(1))
            continue

        # PenFore
        match = re.match(r"PenFore\((\d+),(\d+),(\d+)\)", line)
        if match:
            current_pen_fore = [
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            ]
            continue

        # FillFore
        match = re.match(r"FillFore\((\d+),(\d+),(\d+)\)", line)
        if match:
            current_fill_fore = [
                int(match.group(1)),
                int(match.group(2)),
                int(match.group(3)),
            ]
            continue

        # MoveTo
        match = re.match(r"MoveTo\(([-\d.]+),([-\d.]+)\)", line)
        if match:
            x, y = float(match.group(1)), float(match.group(2))

            # Save previous path if it exists
            if current_path:
                polylines.append(
                    {
                        "points": current_path.copy(),
                        "style": {"pen_size": current_pen_size},
                        "closed_poly_context": in_closed_poly,
                    }
                )

            # Start new path
            current_path = [[x, y]]
            current_pos = [x, y]
            continue

        # LineTo
        match = re.match(r"LineTo\(([-\d.]+),([-\d.]+)\)", line)
        if match:
            x, y = float(match.group(1)), float(match.group(2))
            current_path.append([x, y])
            current_pos = [x, y]
            continue

        # Poly
        match = re.match(r"Poly\((.*)\)", line)
        if match:
            coords_str = match.group(1)
            coords = [float(x) for x in re.findall(r"[-\d.]+", coords_str)]

            # Group into pairs
            points = [[coords[i], coords[i + 1]] for i in range(0, len(coords), 2)]

            polygons.append(
                {
                    "points": points,
                    "fill": {
                        "pattern": current_fill_pat,
                        "fore_color": current_fill_fore,
                    },
                    "pen_size": current_pen_size,
                }
            )
            continue

    # Save last path
    if current_path:
        polylines.append(
            {
                "points": current_path,
                "style": {"pen_size": current_pen_size},
                "closed_poly_context": in_closed_poly,
            }
        )

    return {
        "polylines": polylines,
        "polygons": polygons,
        "metadata": {
            "units": "meters",
            "description": "VectorWorks vacuum vessel side view (as-built)",
        },
    }


def is_closed_path(points, tolerance=0.001):
    """Check if a path forms a closed loop."""
    if len(points) < 3:
        return False
    start = np.array(points[0])
    end = np.array(points[-1])
    return np.linalg.norm(end - start) < tolerance


def find_closed_regions(polylines, tolerance=0.001):
    """Identify closed regions from polylines and convert to polygons."""
    detected_polygons = []
    remaining_polylines = []

    for line in polylines:
        points = line["points"]

        # Check if this polyline forms a closed loop
        if is_closed_path(points, tolerance):
            # Convert to polygon
            detected_polygons.append(
                {
                    "points": points[:-1]
                    if len(points) > 3
                    else points,  # Remove duplicate endpoint
                    "fill": {
                        "pattern": 0,  # No fill by default
                        "fore_color": [65535, 65535, 65535],  # White
                    },
                    "pen_size": line["style"].get("pen_size", 1),
                    "source": "detected_closed_path",
                }
            )
        else:
            remaining_polylines.append(line)

    return detected_polygons, remaining_polylines


def connect_polylines(polylines, tolerance=0.001):
    """Attempt to connect polylines that share endpoints to form closed regions."""
    if not polylines:
        return []

    # Build endpoint map
    endpoints = {}
    for i, line in enumerate(polylines):
        if len(line["points"]) < 2:
            continue
        start = tuple(np.round(line["points"][0], 6))
        end = tuple(np.round(line["points"][-1], 6))

        if start not in endpoints:
            endpoints[start] = []
        if end not in endpoints:
            endpoints[end] = []

        endpoints[start].append(("start", i))
        endpoints[end].append(("end", i))

    # Find closed loops by traversing connections
    closed_regions = []
    visited = set()

    for start_idx, line in enumerate(polylines):
        if start_idx in visited or len(line["points"]) < 2:
            continue

        # Try to build a closed path
        path = [start_idx]
        current_points = line["points"].copy()
        current_end = tuple(np.round(current_points[-1], 6))
        visited.add(start_idx)

        max_iterations = len(polylines)
        for _ in range(max_iterations):
            # Find next connection
            if current_end not in endpoints:
                break

            connections = [c for c in endpoints[current_end] if c[1] not in visited]
            if not connections:
                break

            conn_type, conn_idx = connections[0]
            path.append(conn_idx)
            visited.add(conn_idx)

            next_line = polylines[conn_idx]
            next_points = next_line["points"].copy()

            # Append points (skip first point to avoid duplicates)
            if conn_type == "start":
                current_points.extend(next_points[1:])
                current_end = tuple(np.round(next_points[-1], 6))
            else:  # 'end'
                current_points.extend(next_points[-2::-1])
                current_end = tuple(np.round(next_points[0], 6))

            # Check if we've closed the loop
            if is_closed_path(current_points, tolerance):
                closed_regions.append(
                    {
                        "points": current_points[:-1],
                        "fill": {"pattern": 0, "fore_color": [65535, 65535, 65535]},
                        "pen_size": 1,
                        "source": "connected_polylines",
                        "component_count": len(path),
                    }
                )
                break

    return closed_regions


def simplify_polyline(points, tolerance=0.001):
    """Simplify polyline using Ramer-Douglas-Peucker algorithm."""
    if len(points) < 3:
        return points

    points = np.array(points)

    # Find point with max distance from line
    start = points[0]
    end = points[-1]

    line_vec = end - start
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-10:
        return [start.tolist(), end.tolist()]

    dists = np.abs(np.cross(line_vec, start - points)) / line_len
    max_dist = np.max(dists)
    max_idx = np.argmax(dists)

    if max_dist > tolerance:
        # Recursive split
        left = simplify_polyline(points[: max_idx + 1].tolist(), tolerance)
        right = simplify_polyline(points[max_idx:].tolist(), tolerance)
        return left[:-1] + right
    else:
        return [start.tolist(), end.tolist()]


def main():
    # Parse the script
    geometry = parse_vectorworks_script("vv_side_only_asbuilt.text")

    print(f"Parsed {len(geometry['polylines'])} polylines")
    print(f"Parsed {len(geometry['polygons'])} explicit polygons")

    # Identify closed regions
    print("\nDetecting closed regions...")
    detected_polys, remaining_lines = find_closed_regions(geometry["polylines"])
    print(f"  Found {len(detected_polys)} closed paths")

    # Try to connect polylines to form regions
    print("\nConnecting polylines to find regions...")
    connected_polys = connect_polylines(remaining_lines, tolerance=0.002)
    print(f"  Found {len(connected_polys)} connected regions")

    # Combine all polygons
    all_polygons = geometry["polygons"] + detected_polys + connected_polys

    # Simplify polylines to reduce file size
    print("\nSimplifying polylines...")
    simplified_lines = []
    for i, line in enumerate(remaining_lines):
        original_points = len(line["points"])
        if original_points > 3:
            line["points"] = simplify_polyline(line["points"], tolerance=0.0005)
            if i < 5:  # Show first few
                print(f"  Line {i}: {original_points} -> {len(line['points'])} points")
        simplified_lines.append(line)

    # Simplify polygons
    print("\nSimplifying polygons...")
    for poly in all_polygons:
        if len(poly["points"]) > 10:
            poly["points"] = simplify_polyline(poly["points"], tolerance=0.0005)

    # Update geometry
    geometry["polylines"] = simplified_lines
    geometry["polygons"] = all_polygons

    # Save to JSON
    with open("geometry_data.json", "w") as f:
        json.dump(geometry, f, indent=2)

    print(f"\nSaved to geometry_data.json")

    # Print statistics
    total_points = sum(len(line["points"]) for line in geometry["polylines"])
    total_poly_points = sum(len(p["points"]) for p in geometry["polygons"])
    print(f"\nFinal statistics:")
    print(f"  Polyline segments: {len(geometry['polylines'])}")
    print(f"  Polyline points: {total_points}")
    print(f"  Polygons: {len(geometry['polygons'])}")
    print(f"  Polygon points: {total_poly_points}")


if __name__ == "__main__":
    main()
