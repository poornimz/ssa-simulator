"""Default configurations, physical constants, and SSA presets."""

from __future__ import annotations

from dataclasses import dataclass
import math


EARTH_RADIUS_KM: float = 6378.137


@dataclass
class ObserverConfig:
    """Ground-based optical observatory configuration."""

    name: str = "Haleakala SSA Site (Maui)"
    latitude_deg: float = 20.7081
    longitude_deg: float = -156.2570
    elevation_m: float = 3055.0


@dataclass
class OpticsConfig:
    """Telescope and CMOS/CCD sensor optical configuration."""

    width_px: int = 1024
    height_px: int = 1024
    focal_length_mm: float = 1200.0
    aperture_mm: float = 350.0
    pixel_pitch_um: float = 9.0
    psf_fwhm_arcsec: float = 2.5
    zero_point_mag: float = 23.1  # Reference zero point at 350 mm, QE=0.75 (1 e-/s)
    quantum_efficiency: float = 0.75
    sky_brightness_mag_arcsec2: float = 20.5
    read_noise_e: float = 5.0
    dark_current_e_s: float = 0.1
    gain_e_adu: float = 1.5
    bias_adu: float = 100.0
    bit_depth: int = 16

    @property
    def plate_scale_arcsec_px(self) -> float:
        """Angular pixel scale in arcseconds per pixel."""
        return (self.pixel_pitch_um / (self.focal_length_mm * 1000.0)) * 206264.806247

    @property
    def fov_width_deg(self) -> float:
        """Horizontal field of view in degrees."""
        return (self.width_px * self.plate_scale_arcsec_px) / 3600.0

    @property
    def fov_height_deg(self) -> float:
        """Vertical field of view in degrees."""
        return (self.height_px * self.plate_scale_arcsec_px) / 3600.0

    @property
    def psf_sigma_px(self) -> float:
        """Gaussian PSF standard deviation in pixels."""
        fwhm_px = self.psf_fwhm_arcsec / self.plate_scale_arcsec_px
        return max(0.35, fwhm_px / (2.0 * math.sqrt(2.0 * math.log(2.0))))

    @property
    def effective_zero_point_mag(self) -> float:
        """Instrumental zero point scaled by aperture area and QE."""
        area_ratio = (self.aperture_mm / 350.0) ** 2
        qe_ratio = self.quantum_efficiency / 0.75
        scale = max(1e-6, area_ratio * qe_ratio)
        return self.zero_point_mag + 2.5 * math.log10(scale)

    @property
    def max_adu(self) -> int:
        """Saturation ADU level for sensor bit depth."""
        return (1 << self.bit_depth) - 1


@dataclass
class ExposureConfig:
    """Acquisition exposure, starfield, and RSO radiometry configuration."""

    exposure_time_s: float = 2.0
    star_count: int = 450
    star_mag_min: float = 8.0
    star_mag_max: float = 16.5
    rso_apparent_mag: float = 11.5
    auto_estimate_mag: bool = False
    pointing_offset_x_px: float = 0.0
    pointing_offset_y_px: float = 0.0
    seed: int = 42


PRESET_OBSERVERS: dict[str, ObserverConfig] = {
    "Haleakala SSA Site (Maui)": ObserverConfig(
        name="Haleakala SSA Site (Maui)",
        latitude_deg=20.7081,
        longitude_deg=-156.2570,
        elevation_m=3055.0,
    ),
    "Cerro Paranal (Chile)": ObserverConfig(
        name="Cerro Paranal (Chile)",
        latitude_deg=-24.6275,
        longitude_deg=-70.4044,
        elevation_m=2635.0,
    ),
    "Teide Observatory (Canary Islands)": ObserverConfig(
        name="Teide Observatory (Canary Islands)",
        latitude_deg=28.3000,
        longitude_deg=-16.5097,
        elevation_m=2390.0,
    ),
    "Siding Spring (Australia)": ObserverConfig(
        name="Siding Spring (Australia)",
        latitude_deg=-31.2733,
        longitude_deg=149.0617,
        elevation_m=1165.0,
    ),
}


# Sample TLE presets (epoch around 2024; valid for realistic SGP4 demonstration)
PRESET_TLES: dict[str, str] = {
    "ISS (ZARYA) - LEO": (
        "ISS (ZARYA)\n"
        "1 25544U 98067A   24060.50000000  .00016717  00000-0  10270-3 0  9005\n"
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350441672"
    ),
    "HUBBLE (HST) - LEO": (
        "HST\n"
        "1 20580U 90037B   24060.45000000  .00003210  00000-0  14500-3 0  9991\n"
        "2 20580  28.4698 112.3401 0002815 215.1204 144.9102 15.16204112901234"
    ),
    "STARLINK-1007 - LEO": (
        "STARLINK-1007\n"
        "1 44713U 19074A   24060.52000000  .00001850  00000-0  14200-3 0  9994\n"
        "2 44713  53.0542  84.1205 0001420  92.3410 267.7810 15.06391234241567"
    ),
    "GPS BIIR-2 (PRN 13) - MEO": (
        "GPS BIIR-2\n"
        "1 24876U 97035A   24060.50000000 -.00000045  00000-0  00000+0 0  9998\n"
        "2 24876  55.4120 152.3100 0062100  45.1200 315.4300  2.00563120194512"
    ),
    "GOES-16 - GEO": (
        "GOES 16\n"
        "1 41866U 16071A   24060.50000000 -.00000240  00000-0  00000+0 0  9997\n"
        "2 41866   0.0420  89.4100 0001120 142.3100 218.4500  1.00270125026541"
    ),
}


PRESET_OPTICS: dict[str, OpticsConfig] = {
    "Wide-Field Survey (350mm f/3.4, 1k)": OpticsConfig(
        width_px=1024,
        height_px=1024,
        focal_length_mm=1200.0,
        aperture_mm=350.0,
        pixel_pitch_um=9.0,
        psf_fwhm_arcsec=2.5,
    ),
    "High-Res Tracking (500mm f/8, 1k)": OpticsConfig(
        width_px=1024,
        height_px=1024,
        focal_length_mm=4000.0,
        aperture_mm=500.0,
        pixel_pitch_um=6.5,
        psf_fwhm_arcsec=1.6,
    ),
    "COTS Astrograph (200mm f/4, 768p)": OpticsConfig(
        width_px=768,
        height_px=768,
        focal_length_mm=800.0,
        aperture_mm=200.0,
        pixel_pitch_um=4.63,
        psf_fwhm_arcsec=2.8,
    ),
}