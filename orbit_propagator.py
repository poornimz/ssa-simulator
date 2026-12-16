"""Orbit propagation and coordinate frame transformations using Skyfield & Astropy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

import astropy.units as u
from astropy.coordinates import (
    AltAz,
    EarthLocation,
    GCRS,
    ICRS,
    ITRS,
    SkyCoord,
    TEME,
    get_sun,
)
from astropy.time import Time
import numpy as np
from skyfield.api import EarthSatellite, load

from config import EARTH_RADIUS_KM, ObserverConfig


# Built-in timescale avoids runtime network dependency on finals2000A downloads.
_TIMESCALE = load.timescale(builtin=True)


@dataclass
class TLEEntry:
    """Parsed Two-Line Element set."""

    name: str
    line1: str
    line2: str


@dataclass
class RSOTelemetry:
    """Instantaneous RSO astrodynamic and topocentric optical telemetry."""

    name: str
    epoch_utc: datetime
    eci_gcrs_km: np.ndarray
    eci_vel_kms: np.ndarray
    eci_teme_km: np.ndarray
    subsat_lat_deg: float
    subsat_lon_deg: float
    altitude_km: float
    slant_range_km: float
    azimuth_deg: float
    elevation_deg: float
    is_above_horizon: bool
    topo_ra_deg: float
    topo_dec_deg: float
    dra_cosdec_arcsec_s: float
    ddec_arcsec_s: float
    angular_velocity_arcsec_s: float
    daz_cosalt_arcsec_s: float
    dalt_arcsec_s: float
    position_angle_deg: float
    is_sunlit: bool
    solar_phase_angle_deg: float
    estimated_app_mag: float


@dataclass
class OrbitPassResult:
    """Time-series propagation over an orbital pass window."""

    target_telemetry: RSOTelemetry
    timestamps_utc: list[datetime]
    eci_positions_km: np.ndarray
    subsat_lats_deg: np.ndarray
    subsat_lons_deg: np.ndarray
    elevations_deg: np.ndarray
    azimuths_deg: np.ndarray
    ranges_km: np.ndarray
    angular_velocities_arcsec_s: np.ndarray
    observer_eci_km: np.ndarray
    is_sunlit_arr: np.ndarray


def parse_tle_text(tle_text: str) -> list[TLEEntry]:
    """Parse 2-line or 3-line TLE blocks from raw text."""
    lines = [ln.strip() for ln in tle_text.splitlines() if ln.strip()]
    entries: list[TLEEntry] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and (i + 1) < len(lines) and lines[i + 1].startswith("2 "):
            name = f"RSO-{len(entries) + 1}"
            entries.append(TLEEntry(name=name, line1=lines[i], line2=lines[i + 1]))
            i += 2
        elif (
            (i + 2) < len(lines)
            and not lines[i].startswith(("1 ", "2 "))
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            entries.append(TLEEntry(name=lines[i], line1=lines[i + 1], line2=lines[i + 2]))
            i += 3
        else:
            i += 1

    if not entries:
        raise ValueError(
            "No valid TLE pairs detected. Ensure lines start with '1 ' and '2 '."
        )

    for entry in entries:
        sat = EarthSatellite(entry.line1, entry.line2, entry.name, _TIMESCALE)
        if sat.model.error != 0:
            raise ValueError(f"Invalid TLE checksum/format for '{entry.name}'.")
    return entries


def _ensure_utc(dt_utc: datetime) -> datetime:
    if dt_utc.tzinfo is None:
        return dt_utc.replace(tzinfo=timezone.utc)
    return dt_utc.astimezone(timezone.utc)


def _observer_to_earth_location(observer: ObserverConfig) -> EarthLocation:
    return EarthLocation(
        lat=observer.latitude_deg * u.deg,
        lon=observer.longitude_deg * u.deg,
        height=observer.elevation_m * u.m,
    )


def _compute_solar_lighting(
    sat_gcrs_km: np.ndarray,
    obs_gcrs_km: np.ndarray,
    astro_time: Time,
    slant_range_km: float,
) -> tuple[bool, float, float]:
    """Compute cylindrical Earth-shadow eclipse status, phase angle, and magnitude."""
    sun_coord = get_sun(astro_time)
    sun_vec_km = sun_coord.cartesian.xyz.to(u.km).value
    sun_hat = sun_vec_km / np.linalg.norm(sun_vec_km)

    proj = float(np.dot(sat_gcrs_km, sun_hat))
    perp_sq = float(np.dot(sat_gcrs_km, sat_gcrs_km)) - proj * proj
    is_sunlit = not (proj < 0.0 and perp_sq < (EARTH_RADIUS_KM ** 2))

    rso_to_sun = sun_hat
    rso_to_obs = obs_gcrs_km - sat_gcrs_km
    norm_obs = float(np.linalg.norm(rso_to_obs))
    if norm_obs > 1e-6:
        rso_to_obs_hat = rso_to_obs / norm_obs
        cos_phase = float(np.clip(np.dot(rso_to_sun, rso_to_obs_hat), -1.0, 1.0))
        phase_deg = math.degrees(math.acos(cos_phase))
    else:
        phase_deg = 90.0

    phi = math.radians(phase_deg)
    phase_func = max(1e-4, (math.sin(phi) + (math.pi - phi) * math.cos(phi)) / math.pi)
    std_abs_mag = 5.5
    range_factor = max(1.0, slant_range_km / 1000.0)
    est_mag = std_abs_mag + 5.0 * math.log10(range_factor) - 2.5 * math.log10(phase_func)
    if not is_sunlit:
        est_mag += 8.0

    return is_sunlit, phase_deg, float(np.clip(est_mag, -2.0, 22.0))


def propagate_single_epoch(
    tle: TLEEntry,
    observer: ObserverConfig,
    dt_utc: datetime,
    dt_rate_s: float = 0.5,
) -> RSOTelemetry:
    """Propagate an RSO TLE to a target UTC epoch and transform to topocentric frames."""
    dt_1 = _ensure_utc(dt_utc)
    dt_2 = dt_1 + timedelta(seconds=dt_rate_s)

    sat = EarthSatellite(tle.line1, tle.line2, tle.name, _TIMESCALE)
    sf_times = _TIMESCALE.from_datetimes([dt_1, dt_2])
    geocentric = sat.at(sf_times)

    pos_gcrs_all = geocentric.position.km
    vel_gcrs_all = geocentric.velocity.km_per_s
    pos_1 = pos_gcrs_all[:, 0]
    vel_1 = vel_gcrs_all[:, 0]
    pos_2 = pos_gcrs_all[:, 1]

    astro_t1 = Time(dt_1, scale="utc")
    astro_t2 = Time(dt_2, scale="utc")
    location = _observer_to_earth_location(observer)

    sc_gcrs_1 = SkyCoord(
        x=pos_1[0] * u.km,
        y=pos_1[1] * u.km,
        z=pos_1[2] * u.km,
        representation_type="cartesian",
        frame=GCRS(obstime=astro_t1),
    )
    sc_gcrs_2 = SkyCoord(
        x=pos_2[0] * u.km,
        y=pos_2[1] * u.km,
        z=pos_2[2] * u.km,
        representation_type="cartesian",
        frame=GCRS(obstime=astro_t2),
    )

    sc_teme_1 = sc_gcrs_1.transform_to(TEME(obstime=astro_t1))
    teme_km = np.array(
        [
            sc_teme_1.cartesian.x.to(u.km).value,
            sc_teme_1.cartesian.y.to(u.km).value,
            sc_teme_1.cartesian.z.to(u.km).value,
        ],
        dtype=np.float64,
    )

    sc_itrs_1 = sc_gcrs_1.transform_to(ITRS(obstime=astro_t1))
    geod = EarthLocation.from_geocentric(
        sc_itrs_1.x, sc_itrs_1.y, sc_itrs_1.z
    ).to_geodetic()

    altaz_frame_1 = AltAz(obstime=astro_t1, location=location)
    altaz_frame_2 = AltAz(obstime=astro_t2, location=location)
    sc_altaz_1 = sc_gcrs_1.transform_to(altaz_frame_1)
    sc_altaz_2 = sc_gcrs_2.transform_to(altaz_frame_2)

    # Topocentric apparent RA/Dec (direction vector from observer -> ICRS)
    dir_1 = SkyCoord(az=sc_altaz_1.az, alt=sc_altaz_1.alt, frame=altaz_frame_1).transform_to(
        ICRS()
    )
    dir_2 = SkyCoord(az=sc_altaz_2.az, alt=sc_altaz_2.alt, frame=altaz_frame_2).transform_to(
        ICRS()
    )

    # Strip carried obstime/location attributes so both coords share an identical ICRS frame
    icrs_1 = SkyCoord(ra=dir_1.ra, dec=dir_1.dec, frame="icrs")
    icrs_2 = SkyCoord(ra=dir_2.ra, dec=dir_2.dec, frame="icrs")

    dra_offset, ddec_offset = icrs_1.spherical_offsets_to(icrs_2)
    dra_cosdec_arcsec_s = float(dra_offset.arcsec / dt_rate_s)
    ddec_arcsec_s = float(ddec_offset.arcsec / dt_rate_s)
    angular_vel_arcsec_s = float(icrs_1.separation(icrs_2).arcsec / dt_rate_s)

    # Place both AltAz directions on the same frame for angular offset calculation
    altaz_dir_1 = SkyCoord(az=sc_altaz_1.az, alt=sc_altaz_1.alt, frame=altaz_frame_1)
    altaz_dir_2 = SkyCoord(az=sc_altaz_2.az, alt=sc_altaz_2.alt, frame=altaz_frame_1)
    daz_offset, dalt_offset = altaz_dir_1.spherical_offsets_to(altaz_dir_2)
    daz_cosalt_arcsec_s = float(daz_offset.arcsec / dt_rate_s)
    dalt_arcsec_s = float(dalt_offset.arcsec / dt_rate_s)

    pos_angle_deg = float(math.degrees(math.atan2(dra_cosdec_arcsec_s, ddec_arcsec_s)) % 360.0)

    obs_gcrs_km = location.get_gcrs(astro_t1).cartesian.xyz.to(u.km).value
    slant_range_km = float(sc_altaz_1.distance.to(u.km).value)
    is_sunlit, phase_deg, est_mag = _compute_solar_lighting(
        pos_1, obs_gcrs_km, astro_t1, slant_range_km
    )

    elev_deg = float(sc_altaz_1.alt.deg)

    return RSOTelemetry(
        name=tle.name,
        epoch_utc=dt_1,
        eci_gcrs_km=pos_1.astype(np.float64),
        eci_vel_kms=vel_1.astype(np.float64),
        eci_teme_km=teme_km,
        subsat_lat_deg=float(geod.lat.deg),
        subsat_lon_deg=float(geod.lon.deg),
        altitude_km=float(geod.height.to(u.km).value),
        slant_range_km=slant_range_km,
        azimuth_deg=float(sc_altaz_1.az.deg),
        elevation_deg=elev_deg,
        is_above_horizon=elev_deg > 0.0,
        topo_ra_deg=float(icrs_1.ra.deg),
        topo_dec_deg=float(icrs_1.dec.deg),
        dra_cosdec_arcsec_s=dra_cosdec_arcsec_s,
        ddec_arcsec_s=ddec_arcsec_s,
        angular_velocity_arcsec_s=angular_vel_arcsec_s,
        daz_cosalt_arcsec_s=daz_cosalt_arcsec_s,
        dalt_arcsec_s=dalt_arcsec_s,
        position_angle_deg=pos_angle_deg,
        is_sunlit=is_sunlit,
        solar_phase_angle_deg=phase_deg,
        estimated_app_mag=est_mag,
    )


def propagate_orbit_pass(
    tle: TLEEntry,
    observer: ObserverConfig,
    center_utc: datetime,
    duration_minutes: float = 95.0,
    step_seconds: float = 30.0,
) -> OrbitPassResult:
    """Propagate an RSO across a time window centered on center_utc."""
    center_dt = _ensure_utc(center_utc)
    target_telem = propagate_single_epoch(tle, observer, center_dt)

    half_span_s = 0.5 * duration_minutes * 60.0
    n_steps = max(11, int(round((2.0 * half_span_s) / step_seconds)) + 1)
    offsets_s = np.linspace(-half_span_s, half_span_s, n_steps)
    timestamps = [center_dt + timedelta(seconds=float(s)) for s in offsets_s]

    sat = EarthSatellite(tle.line1, tle.line2, tle.name, _TIMESCALE)
    sf_times = _TIMESCALE.from_datetimes(timestamps)
    geocentric = sat.at(sf_times)
    eci_pos = geocentric.position.km.T.astype(np.float64)

    dt_fd = 0.5
    timestamps_fd = [t + timedelta(seconds=dt_fd) for t in timestamps]
    geocentric_fd = sat.at(_TIMESCALE.from_datetimes(timestamps_fd))
    eci_pos_fd = geocentric_fd.position.km.T.astype(np.float64)

    astro_times = Time(timestamps, scale="utc")
    astro_times_fd = Time(timestamps_fd, scale="utc")
    location = _observer_to_earth_location(observer)

    sc_gcrs = SkyCoord(
        x=eci_pos[:, 0] * u.km,
        y=eci_pos[:, 1] * u.km,
        z=eci_pos[:, 2] * u.km,
        representation_type="cartesian",
        frame=GCRS(obstime=astro_times),
    )
    sc_gcrs_fd = SkyCoord(
        x=eci_pos_fd[:, 0] * u.km,
        y=eci_pos_fd[:, 1] * u.km,
        z=eci_pos_fd[:, 2] * u.km,
        representation_type="cartesian",
        frame=GCRS(obstime=astro_times_fd),
    )

    sc_itrs = sc_gcrs.transform_to(ITRS(obstime=astro_times))
    geod = EarthLocation.from_geocentric(sc_itrs.x, sc_itrs.y, sc_itrs.z).to_geodetic()

    altaz_frame_1 = AltAz(obstime=astro_times, location=location)
    altaz_frame_2 = AltAz(obstime=astro_times_fd, location=location)
    altaz_1 = sc_gcrs.transform_to(altaz_frame_1)
    altaz_2 = sc_gcrs_fd.transform_to(altaz_frame_2)

    dir_1 = SkyCoord(az=altaz_1.az, alt=altaz_1.alt, frame=altaz_frame_1).transform_to(ICRS())
    dir_2 = SkyCoord(az=altaz_2.az, alt=altaz_2.alt, frame=altaz_frame_2).transform_to(ICRS())
    icrs_1 = SkyCoord(ra=dir_1.ra, dec=dir_1.dec, frame="icrs")
    icrs_2 = SkyCoord(ra=dir_2.ra, dec=dir_2.dec, frame="icrs")
    ang_vels = icrs_1.separation(icrs_2).arcsec / dt_fd

    sun_xyz = get_sun(astro_times).cartesian.xyz.to(u.km).value.T
    sun_hats = sun_xyz / np.linalg.norm(sun_xyz, axis=1, keepdims=True)
    proj = np.sum(eci_pos * sun_hats, axis=1)
    perp_sq = np.sum(eci_pos * eci_pos, axis=1) - proj * proj
    is_sunlit_arr = ~((proj < 0.0) & (perp_sq < (EARTH_RADIUS_KM ** 2)))

    obs_eci_km = location.get_gcrs(Time(center_dt, scale="utc")).cartesian.xyz.to(u.km).value

    return OrbitPassResult(
        target_telemetry=target_telem,
        timestamps_utc=timestamps,
        eci_positions_km=eci_pos,
        subsat_lats_deg=np.asarray(geod.lat.deg, dtype=np.float64),
        subsat_lons_deg=np.asarray(geod.lon.deg, dtype=np.float64),
        elevations_deg=np.asarray(altaz_1.alt.deg, dtype=np.float64),
        azimuths_deg=np.asarray(altaz_1.az.deg, dtype=np.float64),
        ranges_km=np.asarray(altaz_1.distance.to(u.km).value, dtype=np.float64),
        angular_velocities_arcsec_s=np.asarray(ang_vels, dtype=np.float64),
        observer_eci_km=np.asarray(obs_eci_km, dtype=np.float64),
        is_sunlit_arr=np.asarray(is_sunlit_arr, dtype=bool),
    )