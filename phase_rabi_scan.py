"""Carrier Rabi-frequency sweeps with measured or digitized phase spectra."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np

import measured_sq_noise as sq


RESULT = Path(__file__).with_name("phase_rabi_scan_results.json")
LOCKED_SOURCES = {
    "Oxford": ("Alice lock", "alice lock.csv"),
    "GTRI": ("729 lock proxy", "tr_dat0011.csv"),
}
CHAO_SOURCE_ID = "GTRI_Chao_FF"
CHAO_CONDITION = "feedback_feedforward"
HIFI_SOURCE_ID = "GTRI_hifi_729_lock"
SEED = 63129
N_MC = 512
N_BANDS = 512
RABI_HZ = np.geomspace(10e3, 10e6, 61)
CHECK_POINTS = (0, 28, 40, len(RABI_HZ)-1)
MINIMUM_STEPS = 48
SAMPLES_PER_FASTEST_PERIOD = 16


def _phase_coefficients(spectrum, count, n_bands, seed):
    """Draw the same phase substreams as generate_segment_noise."""
    frequency, power, _, _ = spectrum.quadrature(n_bands)
    angle = np.stack([
        np.random.default_rng(np.random.SeedSequence([seed, trial]).spawn(3)[2])
        .uniform(0, 2*np.pi, len(frequency))
        for trial in range(count)
    ])
    amplitude = np.sqrt(2*power)
    return frequency, amplitude*np.cos(angle), -amplitude*np.sin(angle)


def _pulse_geometry(dynamics, config, omega, angle, axis, spectrum, dt):
    """Retain the production phase-sampling and propagation grids."""
    duration = angle/omega
    config = replace(config, omega_single_rad_s=omega, max_dt_s=dt)
    segment = dynamics.Segment(0, "Phase-only SQ scan", "sq", 0., duration,
                               (angle, 0.), (axis, 0.))
    n_trace = int(np.ceil(duration/min(dt, 1/(8*spectrum.frequency_hz[-1]))))+1
    times = np.linspace(0., duration, n_trace)
    edges = dynamics._edges(segment, config, {"time_s": times}, dt)
    return config, segment, times, edges


def _pulse_errors(coefficients, phase_times, edges, omega, angle, axis):
    """Vectorize the fixed-frame exact SU(2) midpoint step over trajectories."""
    frequency, cosine_coefficient, sine_coefficient = coefficients
    midpoint = (edges[1:]+edges[:-1])/2
    left = np.searchsorted(phase_times, midpoint, side="right")-1
    weight = (midpoint-phase_times[left])/(phase_times[left+1]-phase_times[left])

    ideal_cos, ideal_sin = np.cos(angle/2), np.sin(angle/2)
    step = omega*np.diff(edges)/2
    diagonal = np.cos(step)
    ground = np.ones(cosine_coefficient.shape[0], dtype=complex)
    excited = np.zeros_like(ground)
    # A broad noise spectrum can require tens of thousands of time samples.
    # Bound the basis and trajectory matrices by processing a few steps at a time.
    for start in range(0, len(step), 4096):
        stop = min(start+4096, len(step))
        section = slice(start, stop)
        first = left[start]
        times = phase_times[first:left[stop-1]+2]
        argument = 2*np.pi*frequency[:, None]*times
        phase = cosine_coefficient @ np.cos(argument) + sine_coefficient @ np.sin(argument)
        column = left[section]-first
        middle_phase = phase[:, column]+weight[section]*(phase[:, column+1]-phase[:, column])
        upper = -1j*np.sin(step[section])*np.exp(1j*(middle_phase-axis))
        for c, b in zip(diagonal[section], upper.T):
            ground, excited = c*ground+b*excited, c*excited-b.conj()*ground
    relative_ground = ideal_cos*ground+1j*ideal_sin*np.exp(-1j*axis)*excited
    relative_excited = 1j*ideal_sin*np.exp(1j*axis)*ground+ideal_cos*excited
    z_error = np.abs(relative_excited)**2
    haar_error = 2/3*(z_error+relative_ground.imag**2)
    return np.stack([z_error, haar_error], axis=1)


def _time_step(spectrum, omega, angle):
    duration = angle/omega
    return min(sq.BASELINE_STEP_S, duration/MINIMUM_STEPS,
               1/(SAMPLES_PER_FASTEST_PERIOD*spectrum.frequency_hz[-1]))


def phase_pulse_errors(dynamics, config, omega, angle, axis, spectrum, *,
                       n_mc=N_MC, n_frequency=N_BANDS, seed=SEED, dt=None):
    """Return per-trajectory basis and Haar errors and the largest step used."""
    step = _time_step(spectrum, omega, angle) if dt is None else dt
    coefficients = _phase_coefficients(spectrum, n_mc, n_frequency, seed)
    _, _, times, edges = _pulse_geometry(dynamics, config, omega, angle, axis, spectrum, step)
    return _pulse_errors(coefficients, times, edges, omega, angle, axis), float(np.max(np.diff(edges)))


def _source_hashes():
    base = sq.GATES
    paths = [Path(__file__), Path(sq.__file__), base/"GTRI/noise_model.py"]
    paths += [base/folder/file for folder in ("oxford", "GTRI")
              for file in ("gate_dynamics.py", "results/noise_mc_continuous.json")]
    paths += [sq.DATA/file for _, file in LOCKED_SOURCES.values()]
    paths.extend((sq.CHAO_DATA, Path(sq.hifi.__file__), sq.hifi.SOURCE_FILES["lock"]))
    return {path.relative_to(base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def phase_filter_grids(spectrum):
    """Return raw and fitted one-sided phase PSD grids on the measured support."""
    f = spectrum.frequency_hz
    longest_pulse_s = 1/(2*RABI_HZ[0])
    nodes = max(16001, int(np.ceil((f[-1]-f[0])*longest_pulse_s*16))+1)
    linear = np.linspace(f[0], f[-1], nodes)
    raw_f = np.unique(np.r_[f, linear])
    raw_psd = np.interp(raw_f, f, spectrum.psd)
    fit = sq.fit_phase(spectrum)
    fit_f = np.geomspace(f[0], f[-1], 16001)
    if nodes > 16001:
        fit_f = np.union1d(fit_f, linear)
    return (raw_f, raw_psd), (fit_f, fit.phase_psd_one_sided(fit_f)), fit


def _scan_spectra():
    for scheme, (label, filename) in LOCKED_SOURCES.items():
        yield scheme, scheme, label, sq.noise.load_spectrum(sq.DATA/filename)
    yield (CHAO_SOURCE_ID, "GTRI", sq.CHAO_LABELS[CHAO_CONDITION],
           sq.chao_measured_inputs()[CHAO_CONDITION])
    spectrum = sq.hifi_measured_inputs()["lock"]
    yield HIFI_SOURCE_ID, "GTRI", spectrum.name, spectrum


def compute_result():
    """Recalculate the sweep and verify batch propagation at representative points."""
    rows, checks, spectra = [], [], {}
    check_count = 32
    for source_id, scheme, label, spectrum in _scan_spectra():
        dynamics, nominal_config, _, pulses = sq.physical_settings(scheme)
        raw_grid, fit_grid, fit = phase_filter_grids(spectrum)
        coefficients = _phase_coefficients(spectrum, N_MC, N_BANDS, SEED)
        check_coefficients = (coefficients[0], *(item[:check_count] for item in coefficients[1:]))
        spectra[source_id] = {"scheme": scheme, "label": label,
                              "filename": Path(spectrum.source).name, "rms_rad": spectrum.rms,
                              "support_hz": spectrum.frequency_hz[[0, -1]].tolist(), "fit": asdict(fit)}
        assert len(pulses) == 2, pulses
        for angle, axis in pulses:
            axis_name = "y" if np.isclose(axis, np.pi/2) else "x"
            pulse = f"R_{axis_name}({'π/2' if np.isclose(angle, np.pi/2) else 'π'})"
            for point, rabi_hz in enumerate(RABI_HZ):
                omega = 2*np.pi*rabi_hz
                dt = _time_step(spectrum, omega, angle)
                config, _, times, edges = _pulse_geometry(
                    dynamics, nominal_config, omega, angle, axis, spectrum, dt)
                errors = _pulse_errors(coefficients, times, edges, omega, angle, axis)
                raw = sq.filter_errors(*raw_grid, omega, angle, "phase", 1.)
                fitted = sq.filter_errors(*fit_grid, omega, angle, "phase", 1.)
                means = errors.mean(axis=0)
                sems = errors.std(axis=0, ddof=1)/np.sqrt(N_MC)
                row = {"source_id": source_id, "scheme": scheme, "label": label,
                       "pulse": pulse, "axis": axis_name,
                       "angle_over_pi": angle/np.pi, "rabi_Hz": float(rabi_hz),
                       "duration_us": 1e6*angle/omega,
                       "dt_ns": 1e9*float(np.max(np.diff(edges)))}
                for i, metric in enumerate(("z", "haar")):
                    row.update({f"{metric}_fit": fitted[i], f"{metric}_raw_filter": raw[i],
                                f"{metric}_MC": means[i], f"{metric}_SEM": sems[i]})
                rows.append(row)
                if point in CHECK_POINTS:
                    production = sq.pulse_trajectory_errors(
                        dynamics, config, omega, angle, axis, spectrum, "phase",
                        n_mc=4, n_frequency=N_BANDS, seed=SEED, dt=dt)
                    discrepancy = np.max(np.abs(production-errors[:len(production)]))
                    assert discrepancy < 5e-13, (source_id, pulse, rabi_hz, discrepancy)
                    _, _, fine_time, fine_edges = _pulse_geometry(
                        dynamics, nominal_config, omega, angle, axis, spectrum, dt/2)
                    fine = _pulse_errors(check_coefficients, fine_time, fine_edges, omega, angle, axis)
                    delta = fine-errors[:check_count]
                    relative_change = np.abs(delta.mean(axis=0))/fine.mean(axis=0)
                    assert np.all(relative_change < 0.01), (source_id, pulse, rabi_hz, relative_change)
                    checks.append({"source_id": source_id, "scheme": scheme,
                                   "pulse": pulse, "rabi_Hz": float(rabi_hz),
                                   "production_paired_trajectories":len(production),
                                   "production_max_absolute_error_difference":float(discrepancy),
                                   "half_step_paired_trajectories":check_count,
                                   "half_step_absolute_mean_change":np.abs(delta.mean(axis=0)).tolist(),
                                   "half_step_relative_mean_change":relative_change.tolist()})
        print(f"{scheme} {label}: phase-only Rabi scan complete", flush=True)
    result = {
        "rows": rows, "checks": checks, "spectra": spectra,
        "settings": {"n_rabi": len(RABI_HZ), "rabi_min_Hz": float(RABI_HZ[0]),
                     "rabi_max_Hz": float(RABI_HZ[-1]), "n_mc": N_MC,
                     "n_frequency": N_BANDS, "seed": SEED,
                     "max_dt_ns": 1e9*sq.BASELINE_STEP_S, "minimum_steps": MINIMUM_STEPS,
                     "samples_per_fastest_period": SAMPLES_PER_FASTEST_PERIOD,
                     "noise": "One-sided phase PSD on measured support. Common phases across Rabi points."},
        "source_sha256": _source_hashes(),
    }
    _verify_result(result)
    RESULT.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    return result


def _verify_result(result):
    rows = result["rows"]
    sources = (*LOCKED_SOURCES, CHAO_SOURCE_ID, HIFI_SOURCE_ID)
    if (set(result["spectra"]) != set(sources)
            or len(rows) != len(sources)*2*len(RABI_HZ)
            or len(result["checks"]) != len(sources)*2*len(CHECK_POINTS)):
        raise ValueError("Incomplete phase-noise scan")
    for source_id in sources:
        for angle_over_pi in (0.5, 1.):
            points = [row for row in rows if row["source_id"] == source_id and
                      np.isclose(row["angle_over_pi"], angle_over_pi)]
            if not np.array_equal([row["rabi_Hz"] for row in points], RABI_HZ):
                raise ValueError(f"Incomplete frequency grid for {source_id} angle {angle_over_pi} pi")
    for suffix in ("fit", "raw_filter", "MC", "SEM"):
        values = [row[f"{metric}_{suffix}"] for row in rows for metric in ("z", "haar")]
        if not np.all(np.isfinite(values) & (np.asarray(values)>0)):
            raise ValueError(f"Invalid scan values for {suffix}")


def load_result():
    """Read a completed scan after checking its source and computation inputs."""
    result = json.loads(RESULT.read_text(encoding="utf8"))
    if result["source_sha256"] != _source_hashes():
        raise ValueError("Phase-noise scan cache differs from inputs")
    _verify_result(result)
    return result


if __name__ == "__main__":
    compute_result()
