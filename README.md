# 🛰️ Space Situational Awareness (SSA) Optical Simulator

A modular, physics-driven Python simulation tool and interactive **Streamlit** dashboard for **Space Situational Awareness (SSA)**. It propagates Resident Space Objects (RSOs) from Two-Line Element (TLE) sets, transforms orbital state vectors into topocentric sky coordinates, renders physically calibrated synthetic optical telescope imagery (FITS/PNG), and exports machine-learning ground-truth annotations (COCO, YOLO, CSV, SNR metrics).

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [First-Principles Physics & Math](#2-first-principles-physics--math)
   - [2.1 Orbit Propagation & Coordinate Transformations](#21-orbit-propagation--coordinate-transformations)
   - [2.2 Topocentric Angular Kinematics](#22-topocentric-angular-kinematics)
   - [2.3 Solar Illumination & Photometric Magnitude](#23-solar-illumination--photometric-magnitude)
   - [2.4 Optical Plate Scale & Tangent-Plane Projection](#24-optical-plate-scale--tangent-plane-projection)
   - [2.5 Analytical PSF & Motion-Blurred Streak Rendering](#25-analytical-psf--motion-blurred-streak-rendering)
   - [2.6 Radiometry, Sensor Noise & Signal-to-Noise Ratio (SNR)](#26-radiometry-sensor-noise--signal-to-noise-ratio-snr)
3. [Project Structure & Module Reference](#3-project-structure--module-reference)
4. [Quickstart & Deployment](#4-quickstart--deployment)
5. [Ground-Truth Export Schema](#5-ground-truth-export-schema)
6. [First-Principles Roadmap & Future Improvements](#6-first-principles-roadmap--future-improvements)

---

## 1. System Architecture

```text
┌───────────────────────────┐
│   TLE + Observer + Optics │  (config.py / Streamlit Sidebar)
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐
│   orbit_propagator.py     │  Skyfield (SGP4 -> GCRS)
│   - ECI / TEME / ITRS     │  Astropy (GCRS -> AltAz -> Topocentric ICRS)
│   - Rates, Eclipse, Phase │
└─────────────┬─────────────┘
              │ RSOTelemetry & OrbitPassResult
              ├──────────────────────────────┐
              ▼                              ▼
┌───────────────────────────┐  ┌───────────────────────────┐
│   image_generator.py      │  │   visualizer.py           │
│   - Power-law starfield   │  │   - 3D ECI orbit plot     │
│   - Analytical erf streak │  │   - 2D ground track map   │
│   - Shot + readout noise  │  │   - COCO / YOLO / CSV     │
│   - 16-bit FITS (WCS)     │  │   - Pass kinematics       │
└─────────────┬─────────────┘  └─────────────┬─────────────┘
              │                              │
              └──────────────┬───────────────┘
                             ▼
               ┌───────────────────────────┐
               │   app.py (Streamlit UI)   │  Interactive Dashboard & Downloads
               └───────────────────────────┘
```

---

## 2. First-Principles Physics & Math

### 2.1 Orbit Propagation & Coordinate Transformations

TLEs encode Brouwer mean orbital elements tailored to the **SGP4/SDP4** analytical perturbation theory (accounting for zonal Earth harmonics $J_2, J_3, J_4$, atmospheric drag via $B^*$, and lunisolar resonance for deep-space orbits).

1. **SGP4 → ECI (`GCRS` & `TEME`):**
   - `Skyfield` evaluates SGP4 at UTC timestamp $t$ and rotates from TEME into **GCRS** (Geocentric Celestial Reference System).
   - `Astropy` maps `GCRS` to **TEME** (True Equator Mean Equinox) for legacy astrodynamics comparisons and to **ITRS** (Earth-fixed) to recover geodetic sub-satellite latitude, longitude, and altitude.
2. **Geocentric → Topocentric (`AltAz` & Apparent `ICRS`):**
   - Given observer geodetic coordinates $(\phi, \lambda, h)$, the topocentric line-of-sight vector is computed via `GCRS -> AltAz(obstime, location)`.
   - Elevation $> 0^\circ$ determines geometric visibility above the local horizon, while the vector norm gives true **slant range** $\rho$ (km).
   - Rotating the topocentric `(Az, Alt)` unit direction back into `ICRS` yields the **topocentric apparent $(\alpha, \delta)$** (RA/Dec) needed to point an optical telescope and align background stars.

### 2.2 Topocentric Angular Kinematics

During an exposure of duration $T_{\text{exp}}$, a sidereally tracked telescope keeps stars stationary while the RSO sweeps across the focal plane at angular velocity:

$$\mu_{\alpha*} = \frac{\Delta \alpha \cos \delta}{\Delta t}, \qquad \mu_{\delta} = \frac{\Delta \delta}{\Delta t}, \qquad \omega = \sqrt{\mu_{\alpha*}^2 + \mu_{\delta}^2} \quad [\text{arcsec/s}]$$

Computed via spherical tangent-plane offsets (`SkyCoord.spherical_offsets_to`) over $\Delta t = 0.5\text{ s}$ so RA wraparound ($0^\circ / 360^\circ$) and polar convergence are handled rigorously.

### 2.3 Solar Illumination & Photometric Magnitude

An optical sensor only sees an RSO if it reflects sunlight (outside Earth's shadow):

1. **Cylindrical Umbral Eclipse Test:** Using the Sun unit vector $\hat{s}$ from Astropy's analytic solar ephemeris (`get_sun`), the RSO is eclipsed if $\mathbf{r}_{\text{sat}} \cdot \hat{s} < 0$ and $\|\mathbf{r}_{\text{sat}} - (\mathbf{r}_{\text{sat}}\cdot\hat{s})\hat{s}\| < R_\oplus$.
2. **Lambertian Sphere Phase Function:** Given solar phase angle $\Phi$ (angle at the RSO between the Sun and observer):

   $$\Psi(\Phi) = \frac{\sin\Phi + (\pi - \Phi)\cos\Phi}{\pi}$$

   The estimated apparent magnitude scales with slant range $\rho$ and phase function $\Psi(\Phi)$:

   $$m_{\text{app}} \approx m_{\text{std}, 1000\text{km}} + 5\log_{10}\!\left(\frac{\rho}{1000\text{ km}}\right) - 2.5\log_{10}\!\big(\Psi(\Phi)\big)$$

### 2.4 Optical Plate Scale & Tangent-Plane Projection

For focal length $f$ (mm) and sensor pixel pitch $p$ ($\mu\text{m}$):

$$\text{plate\_scale} = \frac{p}{1000\,f} \times 206264.806 \quad [\text{arcsec/px}]$$

$$\text{FOV}_x = \frac{W \cdot \text{plate\_scale}}{3600}\text{ deg}, \qquad \text{FOV}_y = \frac{H \cdot \text{plate\_scale}}{3600}\text{ deg}$$

Pixel coordinates follow astronomical **TAN (gnomonic)** convention (**North up, East left**):

$$x = x_c - \frac{\Delta \alpha \cos \delta_0}{\text{plate\_scale}}, \qquad y = y_c - \frac{\Delta \delta}{\text{plate\_scale}}$$

### 2.5 Analytical PSF & Motion-Blurred Streak Rendering

Atmospheric seeing and diffraction blur point sources into a Gaussian Point Spread Function (PSF) with standard deviation:

$$\sigma_{\text{px}} = \frac{\text{FWHM}_{\text{arcsec}}}{2\sqrt{2\ln 2} \cdot \text{plate\_scale}}$$

Rather than discretizing a streak into a finite list of dots (which introduces aliasing and flux error), `image_generator.py` evaluates the **exact analytical integral** of a uniform line segment of length $L$ from $\mathbf{p}_0$ to $\mathbf{p}_1$ convolved with a 2D isotropic Gaussian PSF:

$$I(x, y) = \frac{F_{\text{total}}}{L} \cdot \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{d_\perp^2}{2\sigma^2}\right) \cdot \frac{1}{2}\left[\operatorname{erf}\!\left(\frac{L - s_\parallel}{\sqrt{2}\sigma}\right) - \operatorname{erf}\!\left(\frac{-s_\parallel}{\sqrt{2}\sigma}\right)\right]$$

where $s_\parallel$ and $d_\perp$ are pixel coordinates projected along and perpendicular to the streak tangent vector. This preserves total photon flux to machine precision for both stationary GEO point sources ($L \to 0$) and fast LEO streaks ($L \gg \sigma$).

### 2.6 Radiometry, Sensor Noise & Signal-to-Noise Ratio (SNR)

1. **Photon-to-Electron Flux:** Instrumental zero point scales with aperture area $D^2$ and quantum efficiency $\text{QE}$:

   $$m_{\text{zp, eff}} = m_{\text{zp, ref}} + 2.5\log_{10}\!\left[\left(\frac{D}{350\text{ mm}}\right)^2 \frac{\text{QE}}{0.75}\right]$$

   $$N_{e^-} = T_{\text{exp}} \cdot 10^{-0.4(m - m_{\text{zp, eff}})}$$

2. **Physical Noise Pipeline:**

   $$N_{\text{noisy}} \sim \text{Poisson}\big(N_{\text{stars}} + N_{\text{RSO}} + N_{\text{sky}} + N_{\text{dark}}\big) + \mathcal{N}(0, \sigma_{\text{read}}^2)$$

   $$\text{ADU} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{N_{\text{noisy}}}{g} + B_{\text{bias}}\right),\, 0,\, 2^{b}-1\right)$$

3. **CCD SNR Equation:**

   $$\text{SNR}_{\text{theo}} = \frac{S}{\sqrt{S + n_{\text{pix}}\big(N_{\text{sky}} + N_{\text{dark}} + \sigma_{\text{read}}^2\big)}}$$

---

## 3. Project Structure & Module Reference

| File | Responsibility |
| :--- | :--- |
| `config.py` | Dataclasses (`ObserverConfig`, `OpticsConfig`, `ExposureConfig`), observatory presets, sample LEO/MEO/GEO TLEs, and optical system presets. |
| `orbit_propagator.py` | TLE parsing/validation (`parse_tle_text`), single-epoch propagation (`propagate_single_epoch`), and pass propagation (`propagate_orbit_pass`). |
| `image_generator.py` | Power-law starfield synthesis, analytical `erf` RSO streak rendering, Poisson/Gaussian noise simulation, 16-bit FITS WCS writer, and PNG stretch previews. |
| `visualizer.py` | 3D ECI orbital plot, 2D Earth ground track with antimeridian splitting & 0° horizon footprint, pass elevation/velocity profiles, and COCO/YOLO/CSV exporters. |
| `app.py` | Interactive Streamlit dashboard with sidebar configuration and 3 tabs (*Synthetic Telescope View*, *Astrodynamics & Visibility*, *Benchmarking Metrics*). |
| `requirements.txt` | Python package dependencies (`numpy`, `matplotlib`, `astropy`, `skyfield`, `opencv-python-headless`, `streamlit`). |

---

## 4. Quickstart & Deployment

### Local Execution
```bash
git clone <your-repo-url>
cd ssa_simulator
pip install -r requirements.txt
streamlit run app.py
```
Open **`http://localhost:8501`**.

### Cloud Deployment (Streamlit Community Cloud)
1. Push all project files to a public or private GitHub repository.
2. Verify `requirements.txt` specifies **`opencv-python-headless`** (required for headless Linux containers).
3. Visit **[share.streamlit.io](https://share.streamlit.io)**, connect your repository, set **Main file path** to `app.py`, and click **Deploy**.

> **Offline Reliability:** `orbit_propagator.py` uses Skyfield's `load.timescale(builtin=True)` and Astropy's analytic `get_sun()`, so no external ephemeris downloads are needed at startup.

---

## 5. Ground-Truth Export Schema

The **Synthetic Telescope View** tab exports:
- **Raw & Annotated PNGs** (stretched via `asinh`, `log`, `sqrt`, or `linear`).
- **16-bit FITS** with `RA---TAN` / `DEC--TAN` WCS headers (`CRPIX1/2`, `CRVAL1/2`, `CDELT1/2`, `EXPTIME`, `FOCALLEN`, `SITELAT/LONG`).
- **JSON (COCO-compatible + SSA Kinematics)** containing:
  - `bbox_coco`: `[x_min, y_min, width, height]` (padded by $3\sigma_{\text{psf}}$ and clipped to sensor bounds)
  - `bbox_yolo`: `[class_id, x_center_norm, y_center_norm, width_norm, height_norm]`
  - `streak_kinematics`: sub-pixel `(x_start_px, y_start_px)`, `(x_end_px, y_end_px)`, centroid, length, image angle, angular velocity
  - `radiometry_and_snr`: theoretical CCD SNR, empirical aperture SNR, peak pixel SNR, background electrons/px
- **CSV** tabular summary for batch ML evaluation pipelines.

---

## 6. First-Principles Roadmap & Future Improvements

To evolve this simulator from a controlled benchmarking generator into a high-fidelity SSA digital twin and synthetic-to-real ML training engine, future enhancements follow directly from physical first principles:

### A. Astrodynamics & Orbit Fidelity
1. **High-Precision Numerical Integrator (Cowell's Method):** Replace/supplement SGP4 with a Runge-Kutta / Gauss-Jackson numerical propagator incorporating EGM2008 spherical harmonics, NRLMSISE-00 atmospheric drag, solar radiation pressure (cannonball + SRP area-to-mass), and third-body Sun/Moon gravity.
2. **State Uncertainty & Covariance Propagation:** Propagate $6\times 6$ TLE/state covariance matrices (via Unscented Transform or Monte Carlo particles) to simulate realistic pointing uncertainty ellipses in the telescope FOV.
3. **Topocentric Atmospheric Refraction & Aberration:** Apply Bennett/Saastamoinen refraction correction near low elevation angles ($< 15^\circ$) and diurnal stellar aberration for sub-arcsecond astrometric alignment.

### B. Optical & Atmospheric Physics
4. **Catalog-Driven Starfields (Gaia DR3 / Tycho-2):** Replace synthetic power-law stars with real astrometric catalog queries centered on `(center_ra, center_dec)` to enable plate-solving (`astrometry.net` / tetra3) validation directly on synthetic frames.
5. **Spatially Varying & Non-Gaussian PSFs:** Model Moffat PSFs (capturing Kolmogorov atmospheric turbulence wings $I(r) \propto (1 + (r/\alpha)^2)^{-\beta}$), optical coma/astigmatism off-axis, and diffraction spikes from secondary mirror spider vanes.
6. **Curved & Variable-Brightness Streaks:** Integrate $\mathbf{r}_{\text{sat}}(t)$ across sub-exposure intervals for wide-field long exposures (where LEO trajectories visibly curve) and modulate flux along the streak for **tumbling/rotating debris glints** (sinusoidal/specular RCS lightcurves).
7. **Stray Light & Sky Gradients:** Add lunar phase scattering gradients, twilight extinction (airmass $\sec z$ attenuation), and light-pollution/cirrus cloud background modulation.

### C. Sensor Physics & Detector Artifacts
8. **RSO Rate-Tracking Mode:** Support "shift-and-track" / rate-tracking telescope control where the RSO remains a compact high-SNR point source while background stars stretch into parallel streaks (requires rotating/oriented bounding-box suppression of star streaks).
9. **Sensor Imperfections & Artifacts:** Add Photo-Response Non-Uniformity (PRNU flat-field), Dark Signal Non-Uniformity (DSNU hot pixels), ADC saturation clipping + charge blooming trails on bright stars, readout smear (frame-transfer shutters), and stochastic cosmic-ray hits.

### D. Computer Vision & ML Benchmarking
10. **Oriented Bounding Boxes (OBB) & Segmentation Masks:** Axis-aligned COCO boxes include large background regions for diagonal $45^\circ$ streaks; export rotated OBBs `(cx, cy, length, width, theta)` and pixel-level segmentation masks for streak detectors (e.g., YOLOv8-OBB, U-Net, Hough/Radon pipelines).
11. **Batch Dataset CLI & Multi-Frame Sequences:** Add a headless batch generator producing multi-frame FITS/PNG tracklet sequences (3–5 consecutive exposures with realistic mount jitter and sidereal drift) for multi-frame track-before-detect (TBD) and Initial Orbit Determination (IOD / Gooding / Gauss) benchmarking.
