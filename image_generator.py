"""Synthetic optical telescope frame generator (FITS/PNG, PSF stars, RSO streaks, noise)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math

from astropy.io import fits
import cv2
import numpy as np

from config import ExposureConfig, ObserverConfig, OpticsConfig
from orbit_propagator import RSOTelemetry


try:
    from scipy.special import erf as _erf  # type: ignore
except ImportError:  # Pure-NumPy Abramowitz-Stegun fallback (max error ~1.5e-7)

    def _erf(x: np.ndarray) -> np.ndarray:
        sign = np.sign(x)
        ax = np.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        y = 1.0 - (
            (
                ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                - 0.284496736
            )
            * t
            + 0.254829592
        ) * t * np.exp(-ax * ax)
        return sign * y


@dataclass
class StarRecord:
    """Synthetic background star record."""

    x_px: float
    y_px: float
    ra_deg: float
    dec_deg: float
    mag: float
    flux_e: float


@dataclass
class RSOStreakTruth:
    """Ground-truth kinematics, bounding boxes, and SNR metrics for an RSO streak."""

    name: str
    apparent_mag: float
    flux_total_e: float
    x_start_px: float
    y_start_px: float
    x_end_px: float
    y_end_px: float
    x_center_px: float
    y_center_px: float
    length_px: float
    angle_deg: float
    angular_velocity_arcsec_s: float
    bbox_coco: list[float]  # [x_min, y_min, width, height]
    bbox_yolo: list[float]  # [class_id, x_c_norm, y_c_norm, w_norm, h_norm]
    in_fov: bool
    theoretical_snr: float
    empirical_snr: float
    peak_snr: float
    signal_electrons: float
    bg_electrons_per_px: float
    bg_std_electrons_per_px: float


@dataclass
class SyntheticFrameResult:
    """Complete output of a synthetic telescope exposure."""

    raw_adu: np.ndarray
    clean_signal_e: np.ndarray
    preview_u8: np.ndarray
    annotated_bgr: np.ndarray
    center_ra_deg: float
    center_dec_deg: float
    plate_scale_arcsec_px: float
    fov_width_deg: float
    fov_height_deg: float
    psf_sigma_px: float
    sky_bg_e_px: float
    stars: list[StarRecord]
    rso_truths: list[RSOStreakTruth]
    fits_bytes: bytes
    raw_png_bytes: bytes
    annotated_png_bytes: bytes


def _mag_to_electrons(mag: float, zero_point_mag: float, exposure_s: float) -> float:
    """Convert apparent magnitude to expected total photo-electrons."""
    rate_e_s = 10.0 ** (-0.4 * (mag - zero_point_mag))
    return float(rate_e_s * exposure_s)


def _sky_to_pixel_offsets(
    ra_deg: float,
    dec_deg: float,
    center_ra_deg: float,
    center_dec_deg: float,
    plate_scale_arcsec_px: float,
    width_px: int,
    height_px: int,
) -> tuple[float, float]:
    """Project local sky (RA, Dec) onto tangent-plane pixel coordinates (North up, East left)."""
    dra_deg = ((ra_deg - center_ra_deg + 180.0) % 360.0) - 180.0
    dra_arcsec = dra_deg * math.cos(math.radians(center_dec_deg)) * 3600.0
    ddec_arcsec = (dec_deg - center_dec_deg) * 3600.0

    cx = (width_px - 1) / 2.0
    cy = (height_px - 1) / 2.0
    x_px = cx - (dra_arcsec / plate_scale_arcsec_px)
    y_px = cy - (ddec_arcsec / plate_scale_arcsec_px)
    return float(x_px), float(y_px)


def _render_gaussian_point(
    canvas: np.ndarray,
    x_px: float,
    y_px: float,
    flux_e: float,
    sigma_px: float,
) -> None:
    """Accumulate an isotropic 2D Gaussian PSF into canvas on a local patch."""
    h, w = canvas.shape
    radius = int(math.ceil(4.5 * sigma_px))
    x0 = max(0, int(math.floor(x_px)) - radius)
    x1 = min(w, int(math.ceil(x_px)) + radius + 1)
    y0 = max(0, int(math.floor(y_px)) - radius)
    y1 = min(h, int(math.ceil(y_px)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - x_px
    dy = yy - y_px
    norm = 1.0 / (2.0 * math.pi * sigma_px * sigma_px)
    psf = flux_e * norm * np.exp(-0.5 * (dx * dx + dy * dy) / (sigma_px * sigma_px))
    canvas[y0:y1, x0:x1] += psf


def _render_gaussian_streak(
    canvas: np.ndarray,
    x_start: float,
    y_start: float,
    x_end: float,
    y_end: float,
    flux_e: float,
    sigma_px: float,
) -> None:
    """Analytically convolve a uniform line segment with a 2D Gaussian PSF."""
    dx_seg = x_end - x_start
    dy_seg = y_end - y_start
    length = math.hypot(dx_seg, dy_seg)

    if length < 1e-3:
        _render_gaussian_point(canvas, 0.5 * (x_start + x_end), 0.5 * (y_start + y_end), flux_e, sigma_px)
        return

    h, w = canvas.shape
    pad = int(math.ceil(5.0 * sigma_px))
    x0 = max(0, int(math.floor(min(x_start, x_end))) - pad)
    x1 = min(w, int(math.ceil(max(x_start, x_end))) + pad + 1)
    y0 = max(0, int(math.floor(min(y_start, y_end))) + pad)
    y0 = max(0, int(math.floor(min(y_start, y_end))) - pad)
    y1 = min(h, int(math.ceil(max(y_start, y_end))) + pad + 1)
    if x0 >= x1 or y0 >= y1:
        return

    ux = dx_seg / length
    uy = dy_seg / length
    nx = -uy
    ny = ux

    yy, xx = np.mgrid[y0:y1, x0:x1]
    rx = xx - x_start
    ry = yy - y_start

    s_par = rx * ux + ry * uy
    d_perp = rx * nx + ry * ny

    inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sigma_px)
    transverse = (1.0 / (math.sqrt(2.0 * math.pi) * sigma_px)) * np.exp(
        -0.5 * (d_perp / sigma_px) ** 2
    )
    longitudinal = 0.5 * (
        _erf((length - s_par) * inv_sqrt2_sig) - _erf((-s_par) * inv_sqrt2_sig)
    )
    canvas[y0:y1, x0:x1] += (flux_e / length) * transverse * longitudinal


def _generate_starfield(
    canvas: np.ndarray,
    center_ra_deg: float,
    center_dec_deg: float,
    optics: OpticsConfig,
    exposure: ExposureConfig,
    rng: np.random.Generator,
) -> list[StarRecord]:
    """Generate background stars with a realistic power-law magnitude distribution."""
    h, w = canvas.shape
    plate_scale = optics.plate_scale_arcsec_px
    cos_dec = max(0.05, math.cos(math.radians(center_dec_deg)))

    # Power-law luminosity function: dN/dm ~ 10^(alpha * m), alpha ~ 0.35
    alpha = 0.35
    u_rand = rng.uniform(0.0, 1.0, size=exposure.star_count)
    c0 = 10.0 ** (alpha * exposure.star_mag_min)
    c1 = 10.0 ** (alpha * exposure.star_mag_max)
    mags = np.log10(c0 + u_rand * (c1 - c0)) / alpha

    margin = 10.0
    xs = rng.uniform(-margin, w - 1 + margin, size=exposure.star_count)
    ys = rng.uniform(-margin, h - 1 + margin, size=exposure.star_count)

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    zp = optics.effective_zero_point_mag
    sigma_px = optics.psf_sigma_px

    stars: list[StarRecord] = []
    for x_px, y_px, mag in zip(xs, ys, mags):
        flux_e = _mag_to_electrons(float(mag), zp, exposure.exposure_time_s)
        _render_gaussian_point(canvas, float(x_px), float(y_px), flux_e, sigma_px)

        dra_arcsec = -(float(x_px) - cx) * plate_scale
        ddec_arcsec = -(float(y_px) - cy) * plate_scale
        star_ra = (center_ra_deg + dra_arcsec / (3600.0 * cos_dec)) % 360.0
        star_dec = float(np.clip(center_dec_deg + ddec_arcsec / 3600.0, -90.0, 90.0))
        stars.append(
            StarRecord(
                x_px=float(x_px),
                y_px=float(y_px),
                ra_deg=star_ra,
                dec_deg=star_dec,
                mag=float(mag),
                flux_e=flux_e,
            )
        )
    return stars


def stretch_to_uint8(
    img_adu: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.7,
    mode: str = "asinh",
) -> np.ndarray:
    """Stretch a 16-bit astronomical frame to 8-bit grayscale for visualization."""
    arr = img_adu.astype(np.float64)
    vmin = float(np.percentile(arr, low_pct))
    vmax = float(np.percentile(arr, high_pct))
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)

    if mode == "asinh":
        beta = 10.0
        norm = np.arcsinh(beta * norm) / math.asinh(beta)
    elif mode == "log":
        norm = np.log1p(50.0 * norm) / math.log1p(50.0)
    elif mode == "sqrt":
        norm = np.sqrt(norm)
    # else "linear"

    return np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)


def draw_ground_truth_annotations(
    preview_u8: np.ndarray,
    rso_truths: list[RSOStreakTruth],
) -> np.ndarray:
    """Overlay COCO bounding boxes and sub-pixel start/end markers onto preview image."""
    annotated = cv2.cvtColor(preview_u8, cv2.COLOR_GRAY2BGR)
    h, w = preview_u8.shape

    for truth in rso_truths:
        if not truth.in_fov:
            continue
        x, y, bw, bh = truth.bbox_coco
        p1 = (max(0, int(round(x))), max(0, int(round(y))))
        p2 = (min(w - 1, int(round(x + bw))), min(h - 1, int(round(y + bh))))
        cv2.rectangle(annotated, p1, p2, (0, 255, 128), 1, lineType=cv2.LINE_AA)

        # Sub-pixel start (cyan) and end (magenta) streak endpoint markers
        s_pt = (int(round(truth.x_start_px)), int(round(truth.y_start_px)))
        e_pt = (int(round(truth.x_end_px)), int(round(truth.y_end_px)))
        cv2.circle(annotated, s_pt, 3, (255, 220, 0), 1, lineType=cv2.LINE_AA)
        cv2.circle(annotated, e_pt, 3, (255, 0, 200), 1, lineType=cv2.LINE_AA)

        label = f"{truth.name} | SNR:{truth.empirical_snr:.1f} | L:{truth.length_px:.1f}px"
        ty = max(14, p1[1] - 6)
        cv2.putText(
            annotated,
            label,
            (p1[0], ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 128),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _encode_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG image buffer.")
    return buf.tobytes()


def build_fits_bytes(
    raw_adu: np.ndarray,
    center_ra_deg: float,
    center_dec_deg: float,
    observer: ObserverConfig,
    optics: OpticsConfig,
    exposure: ExposureConfig,
    primary_rso: RSOTelemetry,
) -> bytes:
    """Serialize the synthetic raw ADU image into a FITS buffer with WCS metadata."""
    h, w = raw_adu.shape
    plate_scale_deg = optics.plate_scale_arcsec_px / 3600.0

    hdu = fits.PrimaryHDU(data=raw_adu)
    hdr = hdu.header
    hdr["OBJECT"] = (primary_rso.name[:68], "Primary RSO target")
    hdr["DATE-OBS"] = (primary_rso.epoch_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3], "UTC mid-exposure")
    hdr["EXPTIME"] = (float(exposure.exposure_time_s), "Exposure time (s)")
    hdr["OBSERVAT"] = (observer.name[:68], "Ground observer site")
    hdr["SITELAT"] = (round(observer.latitude_deg, 6), "Observer latitude (deg)")
    hdr["SITELONG"] = (round(observer.longitude_deg, 6), "Observer longitude (deg)")
    hdr["SITEELEV"] = (round(observer.elevation_m, 2), "Observer elevation (m)")
    hdr["FOCALLEN"] = (float(optics.focal_length_mm), "Focal length (mm)")
    hdr["APERTURE"] = (float(optics.aperture_mm), "Aperture diameter (mm)")
    hdr["PIXSIZE"] = (float(optics.pixel_pitch_um), "Pixel pitch (um)")
    hdr["GAIN"] = (float(optics.gain_e_adu), "Sensor gain (e-/ADU)")
    hdr["RDNOISE"] = (float(optics.read_noise_e), "Read noise (e-)")
    hdr["ROWORDER"] = ("TOP-DOWN", "Image array row convention")

    # Standard TAN WCS header (North up, East left, top-down row indexing)
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CRPIX1"] = (w + 1) / 2.0
    hdr["CRPIX2"] = (h + 1) / 2.0
    hdr["CRVAL1"] = float(center_ra_deg)
    hdr["CRVAL2"] = float(center_dec_deg)
    hdr["CDELT1"] = -plate_scale_deg
    hdr["CDELT2"] = -plate_scale_deg
    hdr["RADESYS"] = "ICRS"

    bio = io.BytesIO()
    hdu.writeto(bio, overwrite=True)
    return bio.getvalue()


def _compute_streak_metrics_and_boxes(
    rso: RSOTelemetry,
    x_start: float,
    y_start: float,
    x_end: float,
    y_end: float,
    app_mag: float,
    flux_total_e: float,
    rso_clean_layer_e: np.ndarray,
    noisy_electrons: np.ndarray,
    sky_plus_dark_e: float,
    optics: OpticsConfig,
) -> RSOStreakTruth:
    """Compute COCO/YOLO bounding boxes, theoretical CCD SNR, and empirical SNR."""
    h, w = noisy_electrons.shape
    sigma_px = optics.psf_sigma_px
    pad = 3.0 * sigma_px

    raw_x_min = min(x_start, x_end) - pad
    raw_y_min = min(y_start, y_end) - pad
    raw_x_max = max(x_start, x_end) + pad
    raw_y_max = max(y_start, y_end) + pad

    in_fov = not (raw_x_max < 0 or raw_y_max < 0 or raw_x_min > w or raw_y_min > h)

    x_min = float(np.clip(raw_x_min, 0.0, float(w)))
    y_min = float(np.clip(raw_y_min, 0.0, float(h)))
    x_max = float(np.clip(raw_x_max, 0.0, float(w)))
    y_max = float(np.clip(raw_y_max, 0.0, float(h)))
    bw = max(0.0, x_max - x_min)
    bh = max(0.0, y_max - y_min)

    bbox_coco = [x_min, y_min, bw, bh]
    if w > 0 and h > 0 and bw > 0 and bh > 0:
        bbox_yolo = [
            0,
            (x_min + 0.5 * bw) / w,
            (y_min + 0.5 * bh) / h,
            bw / w,
            bh / h,
        ]
    else:
        bbox_yolo = [0, 0.0, 0.0, 0.0, 0.0]

    length_px = float(math.hypot(x_end - x_start, y_end - y_start))
    # Image-plane streak angle in degrees (-180, 180]
    angle_deg = float(math.degrees(math.atan2(y_end - y_start, x_end - x_start)))

    # Theoretical aperture footprint area in pixels
    n_pix_eff = max(
        math.pi * (2.5 * sigma_px) ** 2,
        length_px * (4.0 * sigma_px) + math.pi * (2.0 * sigma_px) ** 2,
    )
    bg_var_e = sky_plus_dark_e + (optics.read_noise_e ** 2)
    theoretical_snr = float(
        flux_total_e / math.sqrt(max(1e-6, flux_total_e + n_pix_eff * bg_var_e))
    )

    # Empirical SNR measured inside the 2.5-sigma streak support mask
    ix0, iy0 = max(0, int(math.floor(x_min))), max(0, int(math.floor(y_min)))
    ix1, iy1 = min(w, int(math.ceil(x_max))), min(h, int(math.ceil(y_max)))
    bg_std = math.sqrt(bg_var_e)

    if in_fov and ix1 > ix0 and iy1 > iy0:
        patch_clean = rso_clean_layer_e[iy0:iy1, ix0:ix1]
        patch_noisy = noisy_electrons[iy0:iy1, ix0:ix1]
        peak_clean = float(np.max(patch_clean))
        mask = patch_clean >= (0.05 * peak_clean) if peak_clean > 0 else np.ones_like(patch_clean, dtype=bool)
        n_mask = int(np.sum(mask))
        signal_e = float(np.sum(patch_noisy[mask] - sky_plus_dark_e))
        empirical_snr = float(
            signal_e / math.sqrt(max(1e-6, abs(signal_e) + n_mask * bg_var_e))
        )
        peak_snr = float((float(np.max(patch_noisy)) - sky_plus_dark_e) / max(1e-6, bg_std))
    else:
        signal_e = 0.0
        empirical_snr = 0.0
        peak_snr = 0.0

    return RSOStreakTruth(
        name=rso.name,
        apparent_mag=app_mag,
        flux_total_e=flux_total_e,
        x_start_px=x_start,
        y_start_px=y_start,
        x_end_px=x_end,
        y_end_px=y_end,
        x_center_px=0.5 * (x_start + x_end),
        y_center_px=0.5 * (y_start + y_end),
        length_px=length_px,
        angle_deg=angle_deg,
        angular_velocity_arcsec_s=rso.angular_velocity_arcsec_s,
        bbox_coco=bbox_coco,
        bbox_yolo=bbox_yolo,
        in_fov=in_fov,
        theoretical_snr=theoretical_snr,
        empirical_snr=empirical_snr,
        peak_snr=peak_snr,
        signal_electrons=signal_e,
        bg_electrons_per_px=sky_plus_dark_e,
        bg_std_electrons_per_px=bg_std,
    )


def generate_synthetic_frame(
    rso_telemetries: list[RSOTelemetry],
    observer: ObserverConfig,
    optics: OpticsConfig,
    exposure: ExposureConfig,
    primary_index: int = 0,
    stretch_mode: str = "asinh",
) -> SyntheticFrameResult:
    """Render a realistic synthetic optical telescope frame with stars, RSO streaks, and noise.

    Args:
        rso_telemetries: Propagated RSO telemetry list (first/primary sets telescope pointing).
        observer: Observer location config.
        optics: Telescope and sensor parameters.
        exposure: Exposure time, starfield, and radiometry parameters.
        primary_index: Index of primary target RSO used to center the telescope FOV.
        stretch_mode: Intensity stretch mode for 8-bit PNG previews ("asinh", "log", "sqrt", "linear").

    Returns:
        SyntheticFrameResult with raw ADU array, FITS/PNG buffers, and ground-truth labels.
    """
    if not rso_telemetries:
        raise ValueError("At least one RSOTelemetry instance is required.")

    rng = np.random.default_rng(exposure.seed)
    h, w = optics.height_px, optics.width_px
    plate_scale = optics.plate_scale_arcsec_px
    primary = rso_telemetries[primary_index]

    # Telescope pointing: centered on primary RSO minus any user pixel offset
    cos_dec = max(0.05, math.cos(math.radians(primary.topo_dec_deg)))
    center_ra_deg = (
        primary.topo_ra_deg
        + (exposure.pointing_offset_x_px * plate_scale) / (3600.0 * cos_dec)
    ) % 360.0
    center_dec_deg = float(
        np.clip(
            primary.topo_dec_deg + (exposure.pointing_offset_y_px * plate_scale) / 3600.0,
            -90.0,
            90.0,
        )
    )

    # 1. Background starfield (sidereal tracking -> point-source Gaussian PSFs)
    clean_signal_e = np.zeros((h, w), dtype=np.float64)
    stars = _generate_starfield(
        clean_signal_e, center_ra_deg, center_dec_deg, optics, exposure, rng
    )

    # 2. Sky background glow + dark current
    zp = optics.effective_zero_point_mag
    sky_flux_arcsec2_s = 10.0 ** (-0.4 * (optics.sky_brightness_mag_arcsec2 - zp))
    sky_e_px = sky_flux_arcsec2_s * (plate_scale ** 2) * exposure.exposure_time_s
    dark_e_px = optics.dark_current_e_s * exposure.exposure_time_s
    sky_plus_dark_e = sky_e_px + dark_e_px

    # 3. Render RSO streaks dynamically driven by angular velocity & exposure time
    rso_layers: list[tuple[RSOTelemetry, float, float, float, float, float, float, np.ndarray]] = []
    sigma_px = optics.psf_sigma_px

    for idx, rso in enumerate(rso_telemetries):
        app_mag = (
            rso.estimated_app_mag
            if exposure.auto_estimate_mag
            else (exposure.rso_apparent_mag if idx == primary_index else rso.estimated_app_mag)
        )
        flux_total_e = _mag_to_electrons(app_mag, zp, exposure.exposure_time_s)

        x_mid, y_mid = _sky_to_pixel_offsets(
            rso.topo_ra_deg,
            rso.topo_dec_deg,
            center_ra_deg,
            center_dec_deg,
            plate_scale,
            w,
            h,
        )
        # Focal-plane velocity (px/s): +RA -> -x, +Dec -> -y
        vx_px_s = -rso.dra_cosdec_arcsec_s / plate_scale
        vy_px_s = -rso.ddec_arcsec_s / plate_scale
        half_dt = 0.5 * exposure.exposure_time_s
        x_start = x_mid - vx_px_s * half_dt
        y_start = y_mid - vy_px_s * half_dt
        x_end = x_mid + vx_px_s * half_dt
        y_end = y_mid + vy_px_s * half_dt

        rso_layer = np.zeros((h, w), dtype=np.float64)
        _render_gaussian_streak(rso_layer, x_start, y_start, x_end, y_end, flux_total_e, sigma_px)
        clean_signal_e += rso_layer
        rso_layers.append((rso, x_start, y_start, x_end, y_end, app_mag, flux_total_e, rso_layer))

    # 4. Physical sensor noise: Poisson shot noise + Gaussian readout noise
    expected_e = np.clip(clean_signal_e + sky_plus_dark_e, 0.0, 1e10)
    shot_noisy_e = rng.poisson(expected_e).astype(np.float64)
    read_noise_e = rng.normal(0.0, optics.read_noise_e, size=(h, w))
    total_noisy_e = shot_noisy_e + read_noise_e

    raw_adu_f = (total_noisy_e / optics.gain_e_adu) + optics.bias_adu
    raw_adu = np.clip(np.round(raw_adu_f), 0, optics.max_adu).astype(np.uint16)

    # 5. Ground-truth annotations & SNR metrics
    rso_truths = [
        _compute_streak_metrics_and_boxes(
            rso=rso,
            x_start=xs,
            y_start=ys,
            x_end=xe,
            y_end=ye,
            app_mag=mag,
            flux_total_e=flux_e,
            rso_clean_layer_e=layer,
            noisy_electrons=total_noisy_e,
            sky_plus_dark_e=sky_plus_dark_e,
            optics=optics,
        )
        for (rso, xs, ys, xe, ye, mag, flux_e, layer) in rso_layers
    ]

    # 6. Previews and FITS/PNG serialization
    preview_u8 = stretch_to_uint8(raw_adu, mode=stretch_mode)
    annotated_bgr = draw_ground_truth_annotations(preview_u8, rso_truths)
    raw_png_bytes = _encode_png_bytes(preview_u8)
    annotated_png_bytes = _encode_png_bytes(annotated_bgr)
    fits_bytes = build_fits_bytes(
        raw_adu, center_ra_deg, center_dec_deg, observer, optics, exposure, primary
    )

    return SyntheticFrameResult(
        raw_adu=raw_adu,
        clean_signal_e=clean_signal_e,
        preview_u8=preview_u8,
        annotated_bgr=annotated_bgr,
        center_ra_deg=center_ra_deg,
        center_dec_deg=center_dec_deg,
        plate_scale_arcsec_px=plate_scale,
        fov_width_deg=optics.fov_width_deg,
        fov_height_deg=optics.fov_height_deg,
        psf_sigma_px=sigma_px,
        sky_bg_e_px=sky_e_px,
        stars=stars,
        rso_truths=rso_truths,
        fits_bytes=fits_bytes,
        raw_png_bytes=raw_png_bytes,
        annotated_png_bytes=annotated_png_bytes,
    )