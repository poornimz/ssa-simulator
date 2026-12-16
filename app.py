"""Interactive Streamlit Dashboard for SSA Orbit Simulation & Synthetic Telescope Imagery."""

from __future__ import annotations

from datetime import datetime, time, timezone

import cv2
import numpy as np
import streamlit as st

from config import (
    ExposureConfig,
    ObserverConfig,
    OpticsConfig,
    PRESET_OBSERVERS,
    PRESET_OPTICS,
    PRESET_TLES,
)
from image_generator import generate_synthetic_frame
from orbit_propagator import (
    parse_tle_text,
    propagate_orbit_pass,
    propagate_single_epoch,
)
from visualizer import (
    build_telemetry_table_rows,
    export_ground_truth_csv,
    export_ground_truth_json,
    plot_3d_eci_orbit,
    plot_ground_track,
    plot_pass_kinematics,
)


st.set_page_config(
    page_title="SSA Optical Simulation & Synthetic Imagery",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Space Situational Awareness (SSA) Optical Simulator")
st.caption(
    "TLE Orbit Propagation (Skyfield/Astropy) • Synthetic Optical Telescope Frame Generator (OpenCV/NumPy) • Benchmarking Ground Truth"
)


def _sidebar_controls() -> tuple[
    ObserverConfig,
    datetime,
    str,
    OpticsConfig,
    ExposureConfig,
    str,
    float,
    float,
]:
    with st.sidebar:
        st.header("1. Ground Observer")
        obs_choice = st.selectbox(
            "Site Preset",
            list(PRESET_OBSERVERS.keys()) + ["Custom"],
            index=0,
        )
        base_obs = (
            PRESET_OBSERVERS[obs_choice]
            if obs_choice != "Custom"
            else ObserverConfig(name="Custom Observatory")
        )
        col_lat, col_lon = st.columns(2)
        lat = col_lat.number_input("Lat (deg)", -90.0, 90.0, float(base_obs.latitude_deg), format="%.4f")
        lon = col_lon.number_input("Lon (deg)", -180.0, 180.0, float(base_obs.longitude_deg), format="%.4f")
        elev = st.number_input("Elevation (m)", -100.0, 9000.0, float(base_obs.elevation_m), step=50.0)
        observer = ObserverConfig(name=obs_choice, latitude_deg=lat, longitude_deg=lon, elevation_m=elev)

        col_d, col_t = st.columns(2)
        obs_date = col_d.date_input("UTC Date", value=datetime(2024, 3, 1, tzinfo=timezone.utc).date())
        obs_time = col_t.time_input("UTC Time", value=time(7, 45, 0), step=60)
        obs_utc = datetime.combine(obs_date, obs_time, tzinfo=timezone.utc)

        st.divider()
        st.header("2. Target RSO (TLE)")
        tle_mode = st.radio("TLE Source", ["Preset", "Custom Paste"], horizontal=True)
        if tle_mode == "Preset":
            tle_key = st.selectbox("RSO Preset", list(PRESET_TLES.keys()), index=0)
            tle_text = PRESET_TLES[tle_key]
            with st.expander("View Active TLE"):
                st.code(tle_text, language="text")
        else:
            tle_text = st.text_area(
                "Paste 2-line or 3-line TLE(s)",
                value=PRESET_TLES["ISS (ZARYA) - LEO"],
                height=120,
            )

        st.divider()
        st.header("3. Telescope & Sensor Optics")
        opt_preset_key = st.selectbox("Optics Preset", list(PRESET_OPTICS.keys()), index=0)
        base_opt = PRESET_OPTICS[opt_preset_key]

        c1, c2 = st.columns(2)
        width_px = int(c1.selectbox("Width (px)", [512, 768, 1024, 1536, 2048], index=[512, 768, 1024, 1536, 2048].index(base_opt.width_px)))
        height_px = int(c2.selectbox("Height (px)", [512, 768, 1024, 1536, 2048], index=[512, 768, 1024, 1536, 2048].index(base_opt.height_px)))

        c3, c4 = st.columns(2)
        focal_mm = c3.number_input("Focal Len (mm)", 100.0, 10000.0, float(base_opt.focal_length_mm), step=50.0)
        aperture_mm = c4.number_input("Aperture (mm)", 50.0, 4000.0, float(base_opt.aperture_mm), step=25.0)

        c5, c6 = st.columns(2)
        pitch_um = c5.number_input("Pixel Pitch (um)", 1.0, 30.0, float(base_opt.pixel_pitch_um), step=0.5)
        fwhm_arcsec = c6.number_input("PSF FWHM (\")", 0.5, 10.0, float(base_opt.psf_fwhm_arcsec), step=0.1)

        c7, c8 = st.columns(2)
        sky_mag = c7.number_input("Sky (mag/\"^2)", 16.0, 23.0, float(base_opt.sky_brightness_mag_arcsec2), step=0.2)
        read_noise = c8.number_input("Read Noise (e-)", 0.5, 30.0, float(base_opt.read_noise_e), step=0.5)

        optics = OpticsConfig(
            width_px=width_px,
            height_px=height_px,
            focal_length_mm=focal_mm,
            aperture_mm=aperture_mm,
            pixel_pitch_um=pitch_um,
            psf_fwhm_arcsec=fwhm_arcsec,
            sky_brightness_mag_arcsec2=sky_mag,
            read_noise_e=read_noise,
        )
        st.caption(
            f"Plate Scale: **{optics.plate_scale_arcsec_px:.2f}\"/px** • "
            f"FOV: **{optics.fov_width_deg:.2f}° × {optics.fov_height_deg:.2f}°**"
        )

        st.divider()
        st.header("4. Exposure & Radiometry")
        exp_s = st.slider("Exposure Time (s)", 0.1, 15.0, 2.0, step=0.1)
        auto_mag = st.checkbox("Auto-estimate RSO Mag (range + solar phase)", value=False)
        rso_mag = st.slider("Manual RSO Apparent Mag", 3.0, 19.0, 11.5, step=0.1, disabled=auto_mag)
        star_count = st.slider("Background Star Count", 50, 2000, 450, step=50)

        c9, c10 = st.columns(2)
        off_x = c9.number_input("Pointing Offset X (px)", -400.0, 400.0, 0.0, step=10.0)
        off_y = c10.number_input("Pointing Offset Y (px)", -400.0, 400.0, 0.0, step=10.0)
        seed = int(st.number_input("RNG Seed", 0, 99999, 42, step=1))

        stretch_mode = st.selectbox("Display Stretch", ["asinh", "log", "sqrt", "linear"], index=0)

        st.divider()
        st.header("5. Orbit Window")
        pass_dur_min = st.slider("Pass Span (min)", 20.0, 180.0, 95.0, step=5.0)
        pass_step_s = st.selectbox("Sample Step (s)", [15.0, 30.0, 60.0], index=1)

        exposure = ExposureConfig(
            exposure_time_s=exp_s,
            star_count=star_count,
            rso_apparent_mag=rso_mag,
            auto_estimate_mag=auto_mag,
            pointing_offset_x_px=off_x,
            pointing_offset_y_px=off_y,
            seed=seed,
        )

    return observer, obs_utc, tle_text, optics, exposure, stretch_mode, pass_dur_min, float(pass_step_s)


(
    observer,
    obs_utc,
    tle_text,
    optics,
    exposure,
    stretch_mode,
    pass_dur_min,
    pass_step_s,
) = _sidebar_controls()


try:
    tle_entries = parse_tle_text(tle_text)
except ValueError as exc:
    st.error(f"TLE Parse Error: {exc}")
    st.stop()

# Propagate all parsed RSOs at target epoch (first entry is primary target)
telemetries = [propagate_single_epoch(entry, observer, obs_utc) for entry in tle_entries]
primary_tle = tle_entries[0]
primary_telem = telemetries[0]

pass_result = propagate_orbit_pass(
    primary_tle,
    observer,
    obs_utc,
    duration_minutes=pass_dur_min,
    step_seconds=pass_step_s,
)

frame_result = generate_synthetic_frame(
    rso_telemetries=telemetries,
    observer=observer,
    optics=optics,
    exposure=exposure,
    primary_index=0,
    stretch_mode=stretch_mode,
)

# Top-level telemetry summary strip
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Target RSO", primary_telem.name)
m2.metric("Elevation", f"{primary_telem.elevation_deg:.2f}°", "Above Horizon" if primary_telem.is_above_horizon else "Below Horizon")
m3.metric("Azimuth", f"{primary_telem.azimuth_deg:.2f}°")
m4.metric("Slant Range", f"{primary_telem.slant_range_km:,.1f} km")
m5.metric("Angular Velocity", f"{primary_telem.angular_velocity_arcsec_s:.2f} \"/s")
m6.metric("Sunlit / Est. Mag", f"{'Yes' if primary_telem.is_sunlit else 'Eclipsed'} / {primary_telem.estimated_app_mag:.1f}")

if not primary_telem.is_above_horizon:
    st.warning(
        f"⚠️ **{primary_telem.name}** is currently below the local horizon "
        f"(Elevation = {primary_telem.elevation_deg:.2f}°). Synthetic frame still renders the topocentric sky vector for simulation/benchmarking; adjust UTC time or observer site for an overhead pass."
    )

tab_img, tab_astro, tab_bench = st.tabs(
    [
        "🔭 Synthetic Telescope View",
        "🌍 Astrodynamics & Visibility",
        "📊 Benchmarking Metrics",
    ]
)

with tab_img:
    col_raw, col_ann = st.columns(2)
    with col_raw:
        st.subheader("Raw Telescope Frame (Stretched)")
        st.image(
            frame_result.preview_u8,
            caption=(
                f"Pointing RA={frame_result.center_ra_deg:.4f}°, Dec={frame_result.center_dec_deg:.4f}° | "
                f"Exp={exposure.exposure_time_s:.1f}s | Stretch={stretch_mode}"
            ),
            use_container_width=True,
        )
    with col_ann:
        st.subheader("Ground-Truth Overlay (COCO + Sub-pixel Endpoints)")
        annotated_rgb = cv2.cvtColor(frame_result.annotated_bgr, cv2.COLOR_BGR2RGB)
        st.image(
            annotated_rgb,
            caption="Green: COCO BBox • Cyan: Streak Start • Magenta: Streak End",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Export Synthetic Frame & Labels")
    base_fname = f"ssa_{primary_telem.name.replace(' ', '_')}_{obs_utc.strftime('%Y%m%dT%H%M%SZ')}"
    json_str = export_ground_truth_json(frame_result, primary_telem, observer, optics, exposure)
    csv_str = export_ground_truth_csv(frame_result, primary_telem)

    dl1, dl2, dl3, dl4 = st.columns(4)
    dl1.download_button(
        "⬇️ Download Raw PNG",
        data=frame_result.raw_png_bytes,
        file_name=f"{base_fname}_raw.png",
        mime="image/png",
        use_container_width=True,
    )
    dl2.download_button(
        "⬇️ Download Annotated PNG",
        data=frame_result.annotated_png_bytes,
        file_name=f"{base_fname}_annotated.png",
        mime="image/png",
        use_container_width=True,
    )
    dl3.download_button(
        "⬇️ Download FITS (16-bit + WCS)",
        data=frame_result.fits_bytes,
        file_name=f"{base_fname}.fits",
        mime="application/fits",
        use_container_width=True,
    )
    dl4.download_button(
        "⬇️ Download Ground Truth JSON",
        data=json_str,
        file_name=f"{base_fname}_labels.json",
        mime="application/json",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download Ground Truth CSV",
        data=csv_str,
        file_name=f"{base_fname}_labels.csv",
        mime="text/csv",
    )

with tab_astro:
    c_3d, c_2d = st.columns(2)
    with c_3d:
        fig_3d = plot_3d_eci_orbit(pass_result, observer)
        st.pyplot(fig_3d, use_container_width=True)
    with c_2d:
        fig_2d = plot_ground_track(pass_result, observer)
        st.pyplot(fig_2d, use_container_width=True)

    fig_kin = plot_pass_kinematics(pass_result)
    st.pyplot(fig_kin, use_container_width=True)

    st.subheader("Coordinate Frame Telemetry (Epoch)")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("**ECI GCRS / TEME (km)**")
        st.code(
            f"GCRS X,Y,Z: {np.round(primary_telem.eci_gcrs_km, 2).tolist()}\n"
            f"GCRS Vel  : {np.round(primary_telem.eci_vel_kms, 3).tolist()} km/s\n"
            f"TEME X,Y,Z: {np.round(primary_telem.eci_teme_km, 2).tolist()}"
        )
    with f2:
        st.markdown("**Topocentric Apparent (RA/Dec & Alt/Az)**")
        st.code(
            f"RA / Dec  : {primary_telem.topo_ra_deg:.5f}°, {primary_telem.topo_dec_deg:.5f}°\n"
            f"Az / Alt  : {primary_telem.azimuth_deg:.3f}°, {primary_telem.elevation_deg:.3f}°\n"
            f"Sub-point : {primary_telem.subsat_lat_deg:.3f}°, {primary_telem.subsat_lon_deg:.3f}° (Alt {primary_telem.altitude_km:.1f} km)"
        )
    with f3:
        st.markdown("**Angular Rates & Illumination**")
        st.code(
            f"dRA*cosD  : {primary_telem.dra_cosdec_arcsec_s:+.3f} \"/s\n"
            f"dDec      : {primary_telem.ddec_arcsec_s:+.3f} \"/s\n"
            f"PA (EofN) : {primary_telem.position_angle_deg:.2f}°\n"
            f"Phase Ang : {primary_telem.solar_phase_angle_deg:.2f}°"
        )

    st.subheader("Pass Telemetry Table")
    st.dataframe(build_telemetry_table_rows(pass_result), use_container_width=True, height=300)

with tab_bench:
    primary_truth = frame_result.rso_truths[0]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Theoretical CCD SNR", f"{primary_truth.theoretical_snr:.2f}")
    b2.metric("Empirical Streak SNR", f"{primary_truth.empirical_snr:.2f}")
    b3.metric("Peak Pixel SNR", f"{primary_truth.peak_snr:.2f}")
    b4.metric("Streak Length", f"{primary_truth.length_px:.2f} px")

    st.subheader("Streak Kinematics & Radiometric Budget")
    k1, k2 = st.columns(2)
    with k1:
        st.markdown("**Sub-Pixel Streak & Bounding Box Ground Truth**")
        st.json(
            {
                "in_fov": primary_truth.in_fov,
                "x_start_px": round(primary_truth.x_start_px, 4),
                "y_start_px": round(primary_truth.y_start_px, 4),
                "x_end_px": round(primary_truth.x_end_px, 4),
                "y_end_px": round(primary_truth.y_end_px, 4),
                "centroid_px": [round(primary_truth.x_center_px, 4), round(primary_truth.y_center_px, 4)],
                "length_px": round(primary_truth.length_px, 4),
                "image_angle_deg": round(primary_truth.angle_deg, 3),
                "bbox_coco_xywh": [round(v, 3) for v in primary_truth.bbox_coco],
                "bbox_yolo_norm": [primary_truth.bbox_yolo[0]] + [round(v, 6) for v in primary_truth.bbox_yolo[1:]],
            }
        )
    with k2:
        st.markdown("**Sensor Noise & Signal Budget**")
        st.json(
            {
                "apparent_mag_used": round(primary_truth.apparent_mag, 3),
                "effective_zero_point_mag": round(optics.effective_zero_point_mag, 3),
                "expected_rso_electrons": round(primary_truth.flux_total_e, 2),
                "measured_signal_electrons": round(primary_truth.signal_electrons, 2),
                "sky_plus_dark_e_per_px": round(primary_truth.bg_electrons_per_px, 3),
                "background_noise_std_e_per_px": round(primary_truth.bg_std_electrons_per_px, 3),
                "psf_sigma_px": round(frame_result.psf_sigma_px, 4),
                "plate_scale_arcsec_px": round(frame_result.plate_scale_arcsec_px, 4),
                "raw_adu_min_max": [int(np.min(frame_result.raw_adu)), int(np.max(frame_result.raw_adu))],
            }
        )

    st.subheader("Full COCO / SSA Ground-Truth JSON Preview")
    st.code(json_str, language="json")