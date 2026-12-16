"""Astrodynamics plotting (3D ECI, 2D ground track) and COCO/YOLO/CSV ground-truth export."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from matplotlib.figure import Figure
import numpy as np

from config import EARTH_RADIUS_KM, ExposureConfig, ObserverConfig, OpticsConfig
from image_generator import SyntheticFrameResult
from orbit_propagator import OrbitPassResult, RSOTelemetry


# Lightweight simplified continent polygons (lon, lat) for dependency-free ground-track plotting
_CONTINENT_POLYGONS: list[list[tuple[float, float]]] = [
    # North America
    [(-168, 65), (-140, 70), (-95, 72), (-55, 52), (-75, 35), (-82, 25), (-97, 26), (-105, 19), (-84, 9), (-78, 9), (-92, 15), (-112, 24), (-125, 48), (-150, 60), (-168, 65)],
    # South America
    [(-78, 9), (-62, 11), (-50, 1), (-35, -6), (-40, -22), (-55, -35), (-68, -54), (-74, -46), (-71, -18), (-81, -5), (-78, 9)],
    # Europe
    [(-9, 37), (-9, 43), (2, 51), (10, 58), (28, 70), (60, 68), (55, 45), (30, 41), (15, 38), (3, 43), (-5, 36), (-9, 37)],
    # Africa
    [(-17, 15), (-6, 36), (11, 37), (32, 31), (43, 12), (51, 12), (40, -10), (28, -33), (18, -35), (12, -16), (9, 4), (-8, 5), (-17, 15)],
    # Asia
    [(28, 41), (55, 45), (60, 68), (105, 76), (170, 66), (142, 53), (129, 35), (121, 23), (109, 20), (104, 1), (97, 16), (80, 8), (68, 24), (48, 30), (35, 32), (28, 41)],
    # Australia
    [(114, -22), (130, -12), (142, -11), (153, -28), (148, -38), (136, -35), (115, -34), (114, -22)],
    # Greenland
    [(-52, 60), (-42, 60), (-20, 75), (-35, 83), (-68, 77), (-52, 60)],
    # Antarctica
    [(-180, -72), (-120, -74), (-60, -64), (0, -70), (60, -68), (120, -67), (180, -72), (180, -90), (-180, -90), (-180, -72)],
]


def _split_antimeridian(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN breaks when consecutive longitudes jump across +-180 deg."""
    out_lon: list[float] = []
    out_lat: list[float] = []
    for i in range(len(lons)):
        if i > 0 and abs(lons[i] - lons[i - 1]) > 180.0:
            out_lon.append(np.nan)
            out_lat.append(np.nan)
        out_lon.append(float(lons[i]))
        out_lat.append(float(lats[i]))
    return np.asarray(out_lon), np.asarray(out_lat)


def plot_3d_eci_orbit(pass_result: OrbitPassResult, observer: ObserverConfig) -> Figure:
    """Plot 3D ECI (GCRS) Earth sphere, RSO orbital arc, and observer line-of-sight."""
    fig = Figure(figsize=(6.4, 5.6), dpi=120)
    fig.patch.set_facecolor("#0e1117")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0e1117")

    # Wireframe/translucent Earth sphere
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 20)
    ex = EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    ey = EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    ez = EARTH_RADIUS_KM * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(ex, ey, ez, color="#1f4e78", alpha=0.45, linewidth=0.2, edgecolor="#4b8bbe")

    pts = pass_result.eci_positions_km
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#00e5ff", lw=1.8, label="Orbit Trajectory")

    rso_now = pass_result.target_telemetry.eci_gcrs_km
    obs_now = pass_result.observer_eci_km
    ax.scatter(
        [rso_now[0]],
        [rso_now[1]],
        [rso_now[2]],
        color="#ff4b4b",
        s=55,
        label=f"{pass_result.target_telemetry.name}",
    )
    ax.scatter(
        [obs_now[0]],
        [obs_now[1]],
        [obs_now[2]],
        color="#ffd700",
        s=45,
        marker="^",
        label=observer.name,
    )
    # Line-of-sight vector
    ax.plot(
        [obs_now[0], rso_now[0]],
        [obs_now[1], rso_now[1]],
        [obs_now[2], rso_now[2]],
        color="#ffd700",
        ls="--",
        lw=1.3,
        label="Line of Sight",
    )

    max_extent = float(np.max(np.abs(pts))) * 1.15
    max_extent = max(max_extent, EARTH_RADIUS_KM * 1.4)
    ax.set_xlim(-max_extent, max_extent)
    ax.set_ylim(-max_extent, max_extent)
    ax.set_zlim(-max_extent, max_extent)
    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("X GCRS (km)", color="#cfd8dc", fontsize=8)
    ax.set_ylabel("Y GCRS (km)", color="#cfd8dc", fontsize=8)
    ax.set_zlabel("Z GCRS (km)", color="#cfd8dc", fontsize=8)
    ax.tick_params(colors="#90a4ae", labelsize=7)
    ax.set_title("3D ECI (GCRS) Orbital Geometry", color="#eceff1", fontsize=11, pad=10)
    ax.legend(loc="upper left", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#eceff1")
    fig.tight_layout()
    return fig


def plot_ground_track(pass_result: OrbitPassResult, observer: ObserverConfig) -> Figure:
    """Plot 2D equirectangular Earth ground track, visibility footprint, and observer site."""
    fig = Figure(figsize=(7.2, 4.4), dpi=120)
    fig.patch.set_facecolor("#0e1117")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#0a1929")

    for poly in _CONTINENT_POLYGONS:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        ax.fill(xs, ys, color="#1b3a4b", edgecolor="#3d5a80", lw=0.7, zorder=1)

    # Split sunlit vs eclipsed segments cleanly around antimeridian
    lons_split, lats_split = _split_antimeridian(
        pass_result.subsat_lons_deg, pass_result.subsat_lats_deg
    )
    ax.plot(lons_split, lats_split, color="#00e5ff", lw=1.8, label="Ground Track", zorder=3)

    # Visibility horizon circle at current RSO altitude (spherical Earth approximation)
    telem = pass_result.target_telemetry
    cos_rho = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + max(1.0, telem.altitude_km))
    psi = np.arccos(np.clip(cos_rho, -1.0, 1.0))  # central angle in radians
    az = np.linspace(0.0, 2.0 * np.pi, 180)
    lat0 = np.radians(observer.latitude_deg)
    lon0 = np.radians(observer.longitude_deg)
    lat_c = np.arcsin(np.sin(lat0) * np.cos(psi) + np.cos(lat0) * np.sin(psi) * np.cos(az))
    lon_c = lon0 + np.arctan2(
        np.sin(az) * np.sin(psi) * np.cos(lat0),
        np.cos(psi) - np.sin(lat0) * np.sin(lat_c),
    )
    lon_c_deg = ((np.degrees(lon_c) + 180.0) % 360.0) - 180.0
    lat_c_deg = np.degrees(lat_c)
    # Scatter/plot visibility horizon without wrapping lines
    hc_lon, hc_lat = _split_antimeridian(lon_c_deg, lat_c_deg)
    ax.plot(hc_lon, hc_lat, color="#ffd700", ls=":", lw=1.2, label="0 deg Horizon Circle", zorder=2)

    ax.scatter(
        [telem.subsat_lon_deg],
        [telem.subsat_lat_deg],
        color="#ff4b4b",
        s=65,
        zorder=5,
        label=f"{telem.name} Sub-point",
    )
    ax.scatter(
        [observer.longitude_deg],
        [observer.latitude_deg],
        color="#ffd700",
        s=75,
        marker="^",
        zorder=5,
        label=observer.name,
    )

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.grid(color="#263849", linestyle="--", linewidth=0.5, zorder=0)
    ax.tick_params(colors="#90a4ae", labelsize=8)
    ax.set_xlabel("Longitude (deg)", color="#cfd8dc", fontsize=9)
    ax.set_ylabel("Latitude (deg)", color="#cfd8dc", fontsize=9)
    ax.set_title("2D Earth Ground Track & Horizon Footprint", color="#eceff1", fontsize=11)
    ax.legend(loc="lower left", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#eceff1")
    fig.tight_layout()
    return fig


def plot_pass_kinematics(pass_result: OrbitPassResult) -> Figure:
    """Plot elevation angle and angular velocity across the propagated time window."""
    fig = Figure(figsize=(8.0, 3.0), dpi=120)
    fig.patch.set_facecolor("#0e1117")
    ax1 = fig.add_subplot(111)
    ax1.set_facecolor("#0e1117")

    t0 = pass_result.target_telemetry.epoch_utc
    dt_min = np.array([(t - t0).total_seconds() / 60.0 for t in pass_result.timestamps_utc])

    ax1.plot(dt_min, pass_result.elevations_deg, color="#00e5ff", lw=1.8, label="Elevation (deg)")
    ax1.axhline(0.0, color="#ff4b4b", ls="--", lw=1.0, label="Horizon (0 deg)")
    ax1.axvline(0.0, color="#ffd700", ls=":", lw=1.1)
    ax1.set_xlabel("Time Offset from Epoch (min)", color="#cfd8dc", fontsize=9)
    ax1.set_ylabel("Elevation (deg)", color="#00e5ff", fontsize=9)
    ax1.tick_params(colors="#90a4ae", labelsize=8)
    ax1.grid(color="#263849", linestyle="--", linewidth=0.5)

    ax2 = ax1.twinx()
    ax2.plot(
        dt_min,
        pass_result.angular_velocities_arcsec_s,
        color="#ab47bc",
        lw=1.4,
        ls="-.",
        label="Ang. Vel (arcsec/s)",
    )
    ax2.set_ylabel("Angular Velocity (arcsec/s)", color="#ce93d8", fontsize=9)
    ax2.tick_params(colors="#ce93d8", labelsize=8)

    ax1.set_title("Pass Elevation & Apparent Sky Velocity Profile", color="#eceff1", fontsize=10.5)
    fig.tight_layout()
    return fig


def build_telemetry_table_rows(pass_result: OrbitPassResult) -> list[dict[str, Any]]:
    """Build tabular pass telemetry rows suitable for Streamlit dataframe display."""
    rows: list[dict[str, Any]] = []
    for idx, ts in enumerate(pass_result.timestamps_utc):
        elev = float(pass_result.elevations_deg[idx])
        rows.append(
            {
                "UTC Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Elevation (deg)": round(elev, 2),
                "Azimuth (deg)": round(float(pass_result.azimuths_deg[idx]), 2),
                "Range (km)": round(float(pass_result.ranges_km[idx]), 1),
                "Ang. Vel (arcsec/s)": round(float(pass_result.angular_velocities_arcsec_s[idx]), 2),
                "Sub-Lat (deg)": round(float(pass_result.subsat_lats_deg[idx]), 3),
                "Sub-Lon (deg)": round(float(pass_result.subsat_lons_deg[idx]), 3),
                "Sunlit": bool(pass_result.is_sunlit_arr[idx]),
                "Visible": elev > 0.0,
            }
        )
    return rows


def export_ground_truth_json(
    frame_result: SyntheticFrameResult,
    primary_telemetry: RSOTelemetry,
    observer: ObserverConfig,
    optics: OpticsConfig,
    exposure: ExposureConfig,
) -> str:
    """Export COCO-compatible annotations, sub-pixel streak kinematics, and SNR metrics as JSON."""
    h, w = frame_result.raw_adu.shape
    annotations = []
    for idx, truth in enumerate(frame_result.rso_truths):
        x, y, bw, bh = truth.bbox_coco
        annotations.append(
            {
                "id": idx + 1,
                "image_id": 1,
                "category_id": 1,
                "category_name": "RSO_streak",
                "rso_name": truth.name,
                "in_fov": truth.in_fov,
                "bbox_coco": [round(v, 3) for v in truth.bbox_coco],
                "bbox_yolo": [truth.bbox_yolo[0]] + [round(v, 6) for v in truth.bbox_yolo[1:]],
                "area_px": round(bw * bh, 2),
                "streak_kinematics": {
                    "x_start_px": round(truth.x_start_px, 4),
                    "y_start_px": round(truth.y_start_px, 4),
                    "x_end_px": round(truth.x_end_px, 4),
                    "y_end_px": round(truth.y_end_px, 4),
                    "x_center_px": round(truth.x_center_px, 4),
                    "y_center_px": round(truth.y_center_px, 4),
                    "length_px": round(truth.length_px, 4),
                    "angle_deg": round(truth.angle_deg, 3),
                    "angular_velocity_arcsec_s": round(truth.angular_velocity_arcsec_s, 4),
                },
                "radiometry_and_snr": {
                    "apparent_mag": round(truth.apparent_mag, 3),
                    "flux_total_e": round(truth.flux_total_e, 2),
                    "measured_signal_e": round(truth.signal_electrons, 2),
                    "bg_electrons_per_px": round(truth.bg_electrons_per_px, 3),
                    "bg_std_e_per_px": round(truth.bg_std_electrons_per_px, 3),
                    "theoretical_ccd_snr": round(truth.theoretical_snr, 3),
                    "empirical_streak_snr": round(truth.empirical_snr, 3),
                    "peak_pixel_snr": round(truth.peak_snr, 3),
                },
            }
        )

    payload = {
        "info": {
            "description": "Synthetic SSA Optical Telescope Ground Truth",
            "epoch_utc": primary_telemetry.epoch_utc.isoformat(),
            "observer": {
                "name": observer.name,
                "latitude_deg": observer.latitude_deg,
                "longitude_deg": observer.longitude_deg,
                "elevation_m": observer.elevation_m,
            },
            "optics": {
                "width_px": w,
                "height_px": h,
                "focal_length_mm": optics.focal_length_mm,
                "aperture_mm": optics.aperture_mm,
                "pixel_pitch_um": optics.pixel_pitch_um,
                "plate_scale_arcsec_px": round(frame_result.plate_scale_arcsec_px, 4),
                "fov_deg": [
                    round(frame_result.fov_width_deg, 4),
                    round(frame_result.fov_height_deg, 4),
                ],
                "psf_sigma_px": round(frame_result.psf_sigma_px, 4),
            },
            "exposure": {
                "exposure_time_s": exposure.exposure_time_s,
                "center_ra_deg": round(frame_result.center_ra_deg, 6),
                "center_dec_deg": round(frame_result.center_dec_deg, 6),
                "star_count": len(frame_result.stars),
            },
        },
        "images": [
            {
                "id": 1,
                "file_name": f"ssa_{primary_telemetry.name.replace(' ', '_')}.png",
                "width": w,
                "height": h,
            }
        ],
        "categories": [{"id": 1, "name": "RSO_streak"}],
        "annotations": annotations,
    }
    return json.dumps(payload, indent=2)


def export_ground_truth_csv(
    frame_result: SyntheticFrameResult,
    primary_telemetry: RSOTelemetry,
) -> str:
    """Export per-RSO ground-truth bounding boxes, centroids, and SNR metrics as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "epoch_utc",
            "rso_name",
            "in_fov",
            "apparent_mag",
            "x_start_px",
            "y_start_px",
            "x_end_px",
            "y_end_px",
            "x_center_px",
            "y_center_px",
            "length_px",
            "angle_deg",
            "ang_vel_arcsec_s",
            "coco_x",
            "coco_y",
            "coco_w",
            "coco_h",
            "yolo_xc",
            "yolo_yc",
            "yolo_w",
            "yolo_h",
            "theoretical_snr",
            "empirical_snr",
            "peak_snr",
        ]
    )
    epoch_str = primary_telemetry.epoch_utc.isoformat()
    for t in frame_result.rso_truths:
        writer.writerow(
            [
                epoch_str,
                t.name,
                t.in_fov,
                round(t.apparent_mag, 3),
                round(t.x_start_px, 4),
                round(t.y_start_px, 4),
                round(t.x_end_px, 4),
                round(t.y_end_px, 4),
                round(t.x_center_px, 4),
                round(t.y_center_px, 4),
                round(t.length_px, 4),
                round(t.angle_deg, 3),
                round(t.angular_velocity_arcsec_s, 4),
                *[round(v, 3) for v in t.bbox_coco],
                *[round(v, 6) for v in t.bbox_yolo[1:]],
                round(t.theoretical_snr, 3),
                round(t.empirical_snr, 3),
                round(t.peak_snr, 3),
            ]
        )
    return buf.getvalue()