#!/usr/bin/env python3
from pathlib import Path
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev, interp1d

NUM_POINTS = 600
HALF_WIDTH_M = 0.40  # Default track half-width in meters (w_right, w_left)


def load_yaml(file_path: Path) -> dict:
    """Utility to load any YAML structured file cleanly."""
    with file_path.open("r") as file:
        return yaml.safe_load(file)


def find_single_input_pair(input_dir: Path) -> tuple[Path, Path]:
    """Ensure input/ contains strictly one matching .yaml and .pgm pair."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    yaml_files = sorted(input_dir.glob("*.yaml"))
    pgm_files = sorted(input_dir.glob("*.pgm"))

    if len(yaml_files) != 1:
        raise RuntimeError(
            f"Expected exactly 1 .yaml file in '{input_dir}', found {len(yaml_files)}: "
            f"{[f.name for f in yaml_files]}"
        )
    if len(pgm_files) != 1:
        raise RuntimeError(
            f"Expected exactly 1 .pgm file in '{input_dir}', found {len(pgm_files)}: "
            f"{[f.name for f in pgm_files]}"
        )

    yaml_path, pgm_path = yaml_files[0], pgm_files[0]
    if yaml_path.stem != pgm_path.stem:
        raise RuntimeError(
            f"Mismatched filenames in '{input_dir}': '{yaml_path.name}' vs '{pgm_path.name}'"
        )

    return yaml_path, pgm_path


def interpolate_waypoints(waypoints: list[list[float]], num_points: int = NUM_POINTS) -> np.ndarray:
    """Interpolate smooth closed curve through waypoints."""
    if len(waypoints) < 4:
        return np.array(waypoints)

    pts = np.array(waypoints)
    pts_closed = np.vstack([pts, pts[0]])

    try:
        tck, _ = splprep([pts_closed[:, 0], pts_closed[:, 1]], s=0, per=True)
        u_new = np.linspace(0, 1, num_points, endpoint=False)
        interpolated = splev(u_new, tck)
        return np.column_stack(interpolated)
    except Exception:
        print("      Spline interpolation failed, using linear interpolation")
        t = np.linspace(0, 1, len(pts_closed))
        t_new = np.linspace(0, 1, num_points, endpoint=False)
        fx = interp1d(t, pts_closed[:, 0], kind="linear")
        fy = interp1d(t, pts_closed[:, 1], kind="linear")
        return np.column_stack([fx(t_new), fy(t_new)])


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    input_dir = script_dir / "input"
    output_dir = script_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Validating input directory...")
    track_yaml_path, input_img_path = find_single_input_pair(input_dir)
    map_name = track_yaml_path.stem

    print(f"[2/4] Parsing track source metadata file: {track_yaml_path}")
    track_meta = load_yaml(track_yaml_path)

    resolution = float(track_meta["resolution"])
    origin_x = float(track_meta["origin"][0])
    origin_y = float(track_meta["origin"][1])

    output_csv_path = output_dir / f"{map_name}.csv"
    output_png_path = output_dir / f"{map_name}.png"

    if output_csv_path.exists():
        output_csv_path.unlink()
        print(f"      Deleted existing file: {output_csv_path}")

    print(f"[3/4] Loading map: {input_img_path}")
    img = cv2.imread(str(input_img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to find map at: {input_img_path}")

    # Export PNG copy into output/ for F1Tenth-MPPI TrackHandler
    cv2.imwrite(str(output_png_path), img)

    height, width = img.shape
    extent = [origin_x, origin_x + (width * resolution), origin_y, origin_y + (height * resolution)]

    print("\n" + "=" * 70)
    print("MANUAL WAYPOINT TOOL")
    print("=" * 70)
    print("INSTRUCTIONS:")
    print("  • LEFT CLICK: Add waypoint")
    print("  • RIGHT CLICK: Remove last waypoint")
    print("  • MIDDLE CLICK (or 'c'): Clear all waypoints")
    print("  • Press 'i': Toggle interpolation preview")
    print("  • CLOSE WINDOW: Save and finish")
    print("=" * 70)
    print("\nClick waypoints around the track in order...")
    print("The path will automatically close from last point back to first.\n")

    waypoints: list[list[float]] = []
    show_interpolation = [True]

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(img, cmap="gray", extent=extent, origin="upper")
    ax.set_title(
        f"Manual Centerline Creator - {map_name}\n"
        "Left Click: Add | Right Click: Undo | Close: Save",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("World X (Meters)", fontsize=12)
    ax.set_ylabel("World Y (Meters)", fontsize=12)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    waypoint_scatter = ax.scatter(
        [], [], c="red", s=100, zorder=5, edgecolors="white", linewidths=2, label="Waypoints"
    )
    waypoint_line, = ax.plot([], [], "r--", linewidth=1.5, alpha=0.6, label="Connections")
    interpolated_line, = ax.plot([], [], "lime", linewidth=2.5, alpha=0.8, label="Interpolated Path")
    start_marker = ax.scatter(
        [], [], c="green", s=200, marker="*", zorder=6, edgecolors="white", linewidths=2, label="Start Point"
    )
    ax.legend(loc="upper right", fontsize=10)

    def update_plot() -> None:
        if len(waypoints) == 0:
            waypoint_scatter.set_offsets(np.empty((0, 2)))
            waypoint_line.set_data([], [])
            interpolated_line.set_data([], [])
            start_marker.set_offsets(np.empty((0, 2)))
            ax.set_title(
                f"Manual Centerline Creator - {map_name}\n"
                "Waypoints: 0 | Left Click: Add | Right Click: Undo | Close: Save",
                fontsize=14,
                fontweight="bold",
            )
        else:
            wp_array = np.array(waypoints)
            waypoint_scatter.set_offsets(wp_array)

            closed_waypoints = np.vstack([wp_array, wp_array[0]])
            waypoint_line.set_data(closed_waypoints[:, 0], closed_waypoints[:, 1])
            start_marker.set_offsets([waypoints[0]])

            if show_interpolation[0] and len(waypoints) >= 4:
                interpolated = interpolate_waypoints(waypoints, num_points=NUM_POINTS)
                interpolated_line.set_data(interpolated[:, 0], interpolated[:, 1])
            else:
                interpolated_line.set_data([], [])

            ax.set_title(
                f"Manual Centerline Creator - {map_name}\n"
                f"Waypoints: {len(waypoints)} | Interpolation: {'ON' if show_interpolation[0] else 'OFF'} | Close: Save",
                fontsize=14,
                fontweight="bold",
            )

        fig.canvas.draw()

    def onclick(event) -> None:
        if event.inaxes != ax:
            return

        if event.button == 1:
            world_x, world_y = event.xdata, event.ydata
            waypoints.append([world_x, world_y])
            print(f"  Added waypoint {len(waypoints)}: ({world_x:.3f}, {world_y:.3f})")
            update_plot()
        elif event.button == 3:
            if waypoints:
                removed = waypoints.pop()
                print(f"  Removed waypoint: ({removed[0]:.3f}, {removed[1]:.3f})")
                update_plot()
        elif event.button == 2:
            waypoints.clear()
            print("  Cleared all waypoints")
            update_plot()

    def onkey(event) -> None:
        if event.key == "c":
            waypoints.clear()
            print("  Cleared all waypoints")
            update_plot()
        elif event.key == "i":
            show_interpolation[0] = not show_interpolation[0]
            print(f"  Interpolation preview: {'ON' if show_interpolation[0] else 'OFF'}")
            update_plot()

    fig.canvas.mpl_connect("button_press_event", onclick)
    fig.canvas.mpl_connect("key_press_event", onkey)

    update_plot()
    plt.show()

    print("\n[4/4] Processing and saving...")

    if len(waypoints) < 4:
        print("ERROR: Need at least 4 waypoints to create a smooth closed centerline!")
        return

    interpolated_path = interpolate_waypoints(waypoints, num_points=NUM_POINTS)
    w_col = np.full(len(interpolated_path), HALF_WIDTH_M)
    csv_data = np.column_stack((interpolated_path[:, 0], interpolated_path[:, 1], w_col, w_col))

    # Headerless 4-column CSV matching Spielberg_map.csv
    np.savetxt(output_csv_path, csv_data, delimiter=",", fmt="%.4f")

    print(f"\nSuccess! Centerline saved to: {output_csv_path}")
    print(f"         Map PNG saved to:    {output_png_path}")
    print(f"         Manual waypoints:    {len(waypoints)}")
    print(f"         Interpolated points: {len(csv_data)}")
    print(f"         Start point:         ({csv_data[0, 0]:.4f}, {csv_data[0, 1]:.4f})")

    # Final verification plot
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    ax2.imshow(img, cmap="gray", extent=extent, origin="upper")

    wp_array = np.array(waypoints)
    ax2.scatter(
        wp_array[:, 0],
        wp_array[:, 1],
        c="red",
        s=120,
        zorder=5,
        edgecolors="white",
        linewidths=2,
        label=f"Manual Waypoints ({len(waypoints)})",
    )
    ax2.plot(
        csv_data[:, 0],
        csv_data[:, 1],
        "lime",
        linewidth=2.5,
        alpha=0.8,
        label=f"Interpolated Path ({len(csv_data)} pts)",
    )
    ax2.scatter(
        csv_data[0, 0],
        csv_data[0, 1],
        c="green",
        s=250,
        marker="*",
        zorder=6,
        edgecolors="white",
        linewidths=2,
        label="Start Point",
    )

    arrow_spacing = 50
    for i in range(0, len(csv_data) - arrow_spacing, arrow_spacing):
        dx = csv_data[i + arrow_spacing, 0] - csv_data[i, 0]
        dy = csv_data[i + arrow_spacing, 1] - csv_data[i, 1]
        ax2.arrow(
            csv_data[i, 0],
            csv_data[i, 1],
            dx * 0.3,
            dy * 0.3,
            head_width=0.15,
            head_length=0.1,
            fc="blue",
            ec="blue",
            alpha=0.7,
        )

    ax2.set_title(f"Final Manual Centerline - {map_name}", fontsize=14, fontweight="bold")
    ax2.set_xlabel("World X (Meters)", fontsize=12)
    ax2.set_ylabel("World Y (Meters)", fontsize=12)
    ax2.legend(loc="best", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()