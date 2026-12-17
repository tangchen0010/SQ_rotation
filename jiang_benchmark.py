"""Reconstruct the Jiang et al. PRA 107, 042611 (2023) gate-error sweeps.

All spectra in this module use ordinary frequency in Hz.  The paper's
frequency-noise PSD is two-sided.  Gate dynamics use angular frequencies.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import roots_hermite

HERE = Path(__file__).resolve().parent
RABI_HZ = 1e6
OMEGA = 2 * np.pi * RABI_HZ
LADDER_DELTA = 2 * np.pi * 10e9
LADDER_RABI = 2 * np.pi * 100e6
SERVO_HEIGHT = 1100.
SERVO_REFERENCE_FREQUENCY = 234e3
SERVO_REFERENCE_WIDTH = 1.4e3
SERVO_POWER = np.sqrt(8*np.pi) * SERVO_REFERENCE_WIDTH * SERVO_HEIGHT / SERVO_REFERENCE_FREQUENCY**2
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
PAULIS = (X, Y, Z)


def window_transform(frequency_hz, duration_s):
    """Integral from 0 to T of exp(i 2pi f t), including f=0."""
    argument = np.asarray(frequency_hz) * duration_s
    return duration_s * np.exp(1j * np.pi * argument) * np.sinc(argument)


def phase_filter(frequency_hz, omega, angle, *, frame="fixed", metric="state"):
    """Response per rad² of phase noise, for one-sided S_phi^(1).

    State fidelity is for initial |0>; average is Haar gate fidelity.
    The fluctuating frame uses detuning -dphi/dt and defines the target in
    that frame. Fixed-frame comparison instead uses the transverse phase
    term in the optical rotating frame, preserving the frame endpoints.
    """
    f = np.asarray(frequency_hz, dtype=float)
    duration = angle / omega
    drive_hz = omega / (2*np.pi)
    plus = window_transform(f + drive_hz, duration)
    minus = window_transform(f - drive_hz, duration)
    cosine = (plus + minus)/2
    sine = (plus - minus)/(2j)
    if frame == "fixed":
        scale = omega/2
        state_kernel, other_kernel = cosine, sine
    elif frame == "fluctuating":
        scale = np.pi*f
        state_kernel, other_kernel = sine, cosine
    else:
        raise ValueError(frame)
    # For a real scalar perturbation and real filter functions the negative
    # frequency powers equal the positive frequency powers.
    if metric == "state":
        return scale**2 * abs(state_kernel)**2
    if metric == "average":
        return (2/3) * scale**2 * (abs(state_kernel)**2+abs(other_kernel)**2)
    raise ValueError(metric)


def rin_filter(frequency_hz, omega, angle, *, amplitude_fraction=0.5, metric="state"):
    """Response per unit one-sided relative intensity noise."""
    value = (omega*amplitude_fraction/2)**2 * abs(window_transform(frequency_hz, angle/omega))**2
    if metric == "state":
        return value
    if metric == "average":
        return (2/3)*value
    raise ValueError(metric)


def white_error(h, angle, n_lasers=1):
    """Eqs. (79),(96), basis state, wide white frequency noise."""
    return n_lasers * np.pi**3 * h * (angle/(2*np.pi)) / OMEGA


def servo_error(power, center_hz, angle, n_lasers=1):
    """Eqs. (81),(98) for a narrow bump, evaluated with removable poles."""
    return n_lasers * power * phase_filter(center_hz, OMEGA, angle)


def rin_static_error(sigma, angle, n_lasers=1):
    """Eqs. (132),(137), each laser has RMS intensity fluctuation sigma."""
    return n_lasers * (angle*sigma/4)**2


def rin_bandlimited_error(sigma, fc, angle, n_lasers=1):
    """Weak-noise generalization of (132),(137) for the spectrum (138)."""
    from scipy.integrate import quad
    integral = quad(lambda x: np.sinc(x*fc*angle/OMEGA)**2,0.,1.,epsabs=1e-12)[0]
    return rin_static_error(sigma,angle,n_lasers)*integral


def bandlimited_phase_error(h, fc, angle):
    """Numerical integral of Eq. (77), equivalent to Eq. (111)."""
    from scipy.integrate import quad
    drive_hz = OMEGA/(2*np.pi)
    # Remove the f^2 factor by referring to the detuning filter directly.
    # Integrating in x=f/f_drive lets quad resolve even the narrowest band.
    def density(x):
        f = x*drive_hz
        if x == 0:
            kernel = abs((1-np.cos(angle))/OMEGA)**2
        else:
            kernel = phase_filter(f, OMEGA, angle, frame="fluctuating")/(np.pi*f)**2
        return 2*np.pi**2*h*drive_hz*kernel
    return quad(density, 0., fc/drive_hz, epsabs=1e-16, epsrel=1e-9,limit=1000)[0]


def static_detuning_error(h, fc, angle):
    """Eq. (121), leading quasistatic term including the 2pi quartic."""
    order = int(round(angle/np.pi))
    if order % 2:
        return 8*np.pi**2*h*fc/OMEGA**2
    return 48*np.pi**6*(h*fc*angle/(2*np.pi))**2/OMEGA**4


def static_gaussian_error(h, fc, angle):
    """Gaussian average of the static Hamiltonian, Eqs. (117)–(120).

    The phase is fixed during a pulse and the detuning is drawn once.
    Calculate the orthogonal-state probability directly, including the
    very narrow-band 2pi limit where subtracting a fidelity from one
    would lose precision.
    """
    nodes, weights = roots_hermite(48)
    detuning_ratio = 2*np.pi*np.sqrt(4*h*np.asarray(fc)[..., None])*nodes/OMEGA
    strength = np.hypot(1., detuning_ratio)
    relative_shift = detuning_ratio**2/(strength+1.)
    half_angle = angle/2
    excess = half_angle*relative_shift
    sine = np.sin(half_angle+excess)
    in_plane = -np.sin(excess)+np.cos(half_angle)*relative_shift/strength*sine
    out_of_plane = np.sin(half_angle)*detuning_ratio/strength*sine
    return (in_plane**2+out_of_plane**2) @ weights/np.sqrt(np.pi)


def _fixed_harmonics(frequencies, powers, time_s, phases):
    """Jiang (55),(104),(139) with positive-frequency bin powers.

    powers contains the integral of the one-sided PSD in each bin. Thus
    sqrt(2*powers) is the same coefficient as 2*sqrt(S_two_sided*df).
    """
    phase_arg = 2*np.pi*np.asarray(frequencies)[:,None] * time_s
    weight = np.sqrt(2*np.asarray(powers))
    return (np.cos(phases)*weight) @ np.cos(phase_arg) - (np.sin(phases)*weight) @ np.sin(phase_arg)


def _grid_phase(h, fc, time_s, phases):
    """Jiang's finite-band white frequency noise on a uniform Fourier grid."""
    delta_f = fc/phases.shape[-1]
    frequencies = delta_f * np.arange(1, phases.shape[-1]+1)
    powers = 2*h*delta_f/frequencies**2
    return _fixed_harmonics(frequencies, powers, time_s, phases)


def _grid_rin(sigma, fc, time_s, phases):
    delta_f = fc/phases.shape[-1]
    frequencies = delta_f*np.arange(1, phases.shape[-1]+1)
    powers = np.full(len(frequencies), sigma**2/len(frequencies))
    return _fixed_harmonics(frequencies, powers, time_s, phases)


def _bump_trace(power, center, width, time_s, phases):
    """Resolve the normalized Gaussian phase bump, including narrow peaks.

    Midpoint Nyquist phase bins with df=20 kHz would skip the measured
    1.4 kHz bump. Equal-power quantile bins implement the same cosine
    prescription while resolving the noise support for every swept center.
    """
    from scipy.special import ndtri
    n_bands = phases.shape[-1]
    q = (np.arange(n_bands)+.5)/n_bands
    frequencies = center + width*ndtri(q)
    powers = np.full(n_bands, power/n_bands)
    return _fixed_harmonics(frequencies, powers, time_s, phases)


def _mid(samples):
    return (samples[:,1:]+samples[:,:-1])/2


def _state_errors_two_level(time_s, phase, amplitude, angle, *, detuning=None):
    """Basis-state errors using the same exact SU(2) step as the gate code."""
    n_mc = len(phase)
    step = np.diff(time_s)
    axis_phase = _mid(phase)
    drive = OMEGA*_mid(amplitude)
    dz = np.zeros_like(drive) if detuning is None else _mid(detuning)
    half_angle = np.hypot(drive, dz)*step/2
    cos_angle = np.cos(half_angle)
    scale = .5 * step * np.sinc(half_angle/np.pi)
    off = -1j*drive*scale*np.exp(1j*axis_phase)
    u_diag = cos_angle-1j*dz*scale
    x = np.ones(n_mc, dtype=complex)
    y = np.zeros(n_mc, dtype=complex)
    for u, v in zip(u_diag.T, off.T):
        x, y = u*x + v*y, -v.conj()*x + u.conj()*y
    return abs(1j*np.sin(angle/2)*x + np.cos(angle/2)*y)**2


def _state_errors_ladder(time_s, phase_1, phase_2, angle):
    """Full 3-state Eq. (89), gauging each frozen H to a constant matrix.

    Diagonalizing one 3x3 matrix gives each frozen interval's exact
    propagator, including intermediate population and finite-detuning phase.
    The only step approximation is freezing the laser phases at midpoints.
    """
    H = np.array([[0., LADDER_RABI/2, 0.],
                  [LADDER_RABI/2, -LADDER_DELTA/2, LADDER_RABI/2],
                  [0., LADDER_RABI/2, 0.]])
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    dt = (time_s[-1]-time_s[0])/(len(time_s)-1)
    U = (eigenvectors*np.exp(-1j*eigenvalues*dt)) @ eigenvectors.T
    first_phase = _mid(phase_1)
    gauge = np.stack([np.ones_like(first_phase),
                      np.exp(-1j*first_phase),
                      np.exp(-1j*(first_phase+_mid(phase_2)))],axis=-1)
    states = np.zeros((len(phase_1),3),dtype=complex)
    states[:,0] = 1
    for row in gauge.transpose(1,0,2):
        states = ((states*row.conj()) @ U.T)*row
    error = abs(1j*np.sin(angle/2)*states[:,0]+np.cos(angle/2)*states[:,2])**2+abs(states[:,1])**2
    return error


def _quasistatic_detuning_samples(time_s, h, fc, phases, angle):
    """Eq. (108) sampled as detuning, avoiding enormous common phase corners."""
    df = fc/phases.shape[-1]
    frequencies = df*np.arange(1,phases.shape[-1]+1)
    detuning = 2*np.pi*_fixed_harmonics(frequencies,np.full(len(frequencies),2*h*df),time_s,phases)
    # Integrate the same harmonics exactly to make optical phase traces.
    # A constant phase shift has no effect on the source's pi and 2pi tests.
    phase = _grid_phase(h,fc,time_s,phases-np.pi/2)
    phase -= phase[:,:1]
    return detuning, phase


@dataclass(frozen=True)
class Case:
    figure: int
    panel: str
    angle: float
    x: float
    photons: int
    noise: str


def _cases():
    angular_cases = (("a", np.pi),("b", 2*np.pi))
    for figure, photons in ((6,1),(9,2)):
        for panel, angle in angular_cases:
            for h in np.arange(200., 3600.1, 200.):
                yield Case(figure,panel,angle,h,photons,"white_phase")
    for figure, photons, samples in ((7,1,18),(10,2,31)):
        for panel, angle in angular_cases:
            for ratio in np.linspace(.12,2.1,samples):
                yield Case(figure,panel,angle,ratio,photons,"servo_center")
    for panel, angle in angular_cases:
        for power in np.logspace(-5,-.8,9):
            yield Case(8,panel,angle,power,1,"servo_power")
        for ratio in np.geomspace(1e-4,6.,26):
            yield Case(11,panel,angle,ratio,1,"bandlimited_phase")
    for figure, photons in ((14,1),(15,2)):
        for panel, angle in angular_cases:
            xmax = .10 if photons==1 else (.06 if panel=="a" else .04)
            for sigma in np.linspace(.01,xmax,8):
                yield Case(figure,panel,angle,sigma,photons,"rin_sigma")
        for panel, angle in (("c",np.pi),("d",2*np.pi)):
            for ratio in np.geomspace(.01,2.,20):
                yield Case(figure,panel,angle,ratio,photons,"rin_cutoff")


def _stats(sample):
    return {"mean": float(np.mean(sample)),
            "sd": float(np.std(sample,ddof=1)),
            "sem": float(np.std(sample,ddof=1)/np.sqrt(len(sample)))}


def _repo_module(scheme):
    """Load each standalone notebook's modules with their local imports."""
    path = str(HERE.parent/scheme)
    shared_names = ("gate_dynamics","atomic_response","noise_model","parameters",
                    "hyperfine_scattering","quadrupole_controls","single_qubit_controls")
    original = {name:sys.modules.pop(name,None) for name in shared_names}
    sys.path.insert(0,path)
    try:
        return importlib.import_module("gate_dynamics")
    finally:
        sys.path.remove(path)
        for name in shared_names:
            sys.modules.pop(name,None)
            if original[name] is not None:
                sys.modules[name] = original[name]


def repo_state_error(module, omega, angle, time_s, phase, fractional_intensity_1,
                     fractional_intensity_2=None, axis=0.):
    """Use the actual Oxford/GTRI gate propagator for a single addressed ion."""
    cfg = module.GateConfig(omega_up_rad_s=0.,omega_down_rad_s=0.,eta=(0.,0.),
                            omega_mode_rad_s=OMEGA,omega_single_rad_s=(omega,omega),
                            max_dt_s=np.max(np.diff(time_s)))
    seg = module.Segment(0,"benchmark","sq",0.,angle/omega,(angle,0.),(axis,0.))
    r1 = np.asarray(fractional_intensity_1)
    r2 = r1 if fractional_intensity_2 is None else np.asarray(fractional_intensity_2)
    trace = {"time_s": time_s, "phase_rad": phase,
             "raman_amplitude": np.sqrt((1+r1)*(1+r2)), "relative_intensity_1": r1}
    u = module.single_qubit_unitary(cfg,seg,trace=(trace,None))
    ideal = module.single_qubit_unitary(cfg,seg)
    psi_actual = u[:,0]
    psi_ideal = ideal[:,0]
    perpendicular = psi_actual-psi_ideal*np.vdot(psi_ideal,psi_actual)
    return float(np.vdot(perpendicular,perpendicular).real)


def _one_case(case, n_mc, rng):
    angle, kind, x = case.angle, case.noise, case.x
    duration = angle/OMEGA
    # At 10 MHz this puts 50 intervals per highest Fourier period, beyond
    # the source Nyquist mesh. Midpoint propagation converges quadratically.
    n_segments = max(128,int(np.ceil(duration/2e-9)))
    if case.photons==2 and kind not in ("rin_sigma","rin_cutoff"):
        n_segments *= 4
    t = np.linspace(0.,duration,n_segments+1)
    is_rin = kind.startswith("rin_")
    traces = []
    alternative = {}
    for _ in range(case.photons):
        n_freq = 500 if kind=="white_phase" else 96
        phases = rng.uniform(0,2*np.pi,(n_mc,n_freq))
        if kind=="white_phase":
            trace = _grid_phase(x,10e6,t,phases)
            theory = white_error(x,angle,case.photons)
        elif kind in ("servo_center","servo_power"):
            center = x*RABI_HZ if kind=="servo_center" else 1.2e6
            power = SERVO_POWER if kind=="servo_center" else x
            width = power*center**2/(np.sqrt(8*np.pi)*SERVO_HEIGHT) if kind=="servo_center" else SERVO_REFERENCE_WIDTH
            trace = _bump_trace(power,center,width,t,phases)
            theory = servo_error(power,center,angle,case.photons)
            if kind=="servo_center":
                alternative["printed_prose_larger_bump"] = float(servo_error(.00027,center,angle,case.photons))
            else:
                alternative["printed_prose_234_kHz"] = float(servo_error(power,234e3,angle,case.photons))
        elif kind=="bandlimited_phase":
            detuning, trace = _quasistatic_detuning_samples(t,3180.,x*RABI_HZ,phases,angle)
            theory = bandlimited_phase_error(3180.,x*RABI_HZ,angle)
            alternative["quasistatic"] = static_detuning_error(3180.,x*RABI_HZ,angle)
            alternative["static_gaussian"] = float(static_gaussian_error(3180.,x*RABI_HZ,angle))
        else:
            sigma = x if kind=="rin_sigma" else .05
            fc = (.1 if kind=="rin_sigma" else x)*RABI_HZ
            trace = _grid_rin(sigma,fc,t,phases)
            theory = rin_static_error(sigma,angle,case.photons)
            alternative["finite_band_rin"] = float(rin_bandlimited_error(sigma,fc,angle,case.photons))
        traces.append(trace)
    zeros = np.zeros_like(traces[0])
    ones = np.ones_like(zeros)
    if is_rin:
        first = traces[0]
        second = traces[1] if case.photons==2 else zeros
        jiang_amplitude = (1+first/2)*(1+second/2)
        repo_amplitude = np.sqrt((1+first)*(1+second))
        jiang = _state_errors_two_level(t,zeros,jiang_amplitude,angle)
        repository = _state_errors_two_level(t,zeros,repo_amplitude,angle)
        phase = zeros
    else:
        first = second = zeros
        phase = sum(traces)
        if case.photons == 2:
            jiang = _state_errors_ladder(t,*traces,angle)
            alternative["intermediate_baseline"] = float(_state_errors_ladder(t,zeros[:1],zeros[:1],angle)[0])
        elif kind=="bandlimited_phase":
            jiang = _state_errors_two_level(t,zeros,ones,angle,detuning=detuning)
        else:
            jiang = _state_errors_two_level(t,phase,ones,angle)
        repository = _state_errors_two_level(t,phase,ones,angle)
    row = {**asdict(case),"theory": float(theory),"jiang": _stats(jiang),
           "repository": _stats(repository),"paired_difference": _stats(repository-jiang),
           "alternative": alternative}
    return row, (t,phase[0],first[0],second[0],float(repository[0]))


def run_benchmark(n_mc=256, seed=20261123):
    """Return all eight figure data sets plus independent source-code checks."""
    if n_mc<2:
        raise ValueError("Sample uncertainty requires at least two trajectories")
    rng = np.random.default_rng(seed)
    models = {"Oxford":_repo_module("oxford"),"GTRI":_repo_module("GTRI")}
    rows = defaultdict(list)
    checked = set()
    comparisons = []
    for case in _cases():
        row, reference = _one_case(case,n_mc,rng)
        rows[case.figure].append(row)
        key = (case.figure,case.panel)
        if key in checked:
            continue
        checked.add(key)
        t,phase,r1,r2,target = reference
        name = "Oxford" if case.photons==2 else "GTRI"
        actual = repo_state_error(models[name],OMEGA,case.angle,t,phase,r1,r2)
        comparisons.append({"figure":case.figure,"panel":case.panel,"model":name,
                            "vectorized_error":target,"production_error":actual,
                            "difference": abs(actual-target)})
    return {
        "n_mc":n_mc,"seed":seed,"figures":dict(rows),"production_replay":comparisons,
        "source_sha256":source_hashes(),
        "parameters":{
            "rabi_Hz":RABI_HZ,"white_cutoff_Hz":10e6,"white_frequency_bins":500,
            "servo_reference_Hz":SERVO_REFERENCE_FREQUENCY,"servo_reference_width_Hz":SERVO_REFERENCE_WIDTH,
            "servo_height_Hz2_per_Hz":SERVO_HEIGHT,"servo_integrated_phase_variance":SERVO_POWER,
            "servo_power_scan_center_Hz":1.2e6,"bandlimited_h0_Hz2_per_Hz":3180.,
            "ladder_delta_rad_s":LADDER_DELTA,"ladder_single_rabi_rad_s":LADDER_RABI,
            "intensity_sigma_scan_cutoff_Hz":.1*RABI_HZ,"intensity_bandwidth_scan_sigma":.05,
        },
    }


def source_hashes():
    paths = (Path(__file__), HERE.parent/"oxford/gate_dynamics.py",
             HERE.parent/"GTRI/gate_dynamics.py")
    return {p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def load_benchmark(path=None, n_mc=256, seed=20261123):
    """Read an executed reference sweep after checking sources and settings."""
    path = HERE/"jiang_benchmark_results.json" if path is None else Path(path)
    result = json.loads(path.read_text(encoding="utf8"))
    if result["source_sha256"]!=source_hashes() or result["n_mc"]!=n_mc or result["seed"]!=seed:
        raise ValueError("Benchmark cache differs from the requested configuration or source files")
    checks = verify_benchmark(result)
    if not checks["all_passed"]:
        raise ValueError(checks)
    return result


def verify_benchmark(result):
    """Analytic limiting cases plus actual gate-dynamics round-trip tests."""
    from scipy.integrate import quad
    angle = np.pi
    white_integral = bandlimited_phase_error(100.,500*RABI_HZ,angle)
    white_exact = white_error(100.,angle)
    narrow = bandlimited_phase_error(100.,RABI_HZ*1e-4,angle)
    quasi = static_detuning_error(100.,RABI_HZ*1e-4,angle)
    exact_static = [static_gaussian_error(3180.,100.,a) for a in (np.pi,2*np.pi)]
    static_limits = [static_detuning_error(3180.,100.,a) for a in (np.pi,2*np.pi)]
    variance = 2e-4
    # Quasistatic Gaussian RIN with the printed one-photon linearization.
    nodes, weights = roots_hermite(32)
    numerical = np.dot(weights,np.sin(angle*np.sqrt(2*variance)*nodes/4)**2)/np.sqrt(np.pi)
    expected = (1-np.exp(-2*(angle/4)**2*variance))/2
    # Fourier integral gives the same answer as time-domain integration.
    f = .82*RABI_HZ
    t = angle/OMEGA
    target = quad(lambda u:np.cos(OMEGA*u)*np.cos(2*np.pi*f*u),0,t)[0] + 1j*quad(
        lambda u:np.cos(OMEGA*u)*np.sin(2*np.pi*f*u),0,t
    )[0]
    frame_consistency = max(abs(phase_filter(f,OMEGA,a)-phase_filter(
        f,OMEGA,a,frame="fluctuating")) for a in (np.pi,2*np.pi))
    replay = max(row["difference"] for row in result["production_replay"])
    checks = {
        "Eq79_white_integral":abs(white_integral/white_exact-1)<1e-6,
        "Eq121_pi_narrow_limit":abs(narrow/quasi-1)<1e-6,
        "static_Gaussian_pi_and_2pi_narrow_limits":np.allclose(exact_static,static_limits,rtol=1e-5,atol=0.),
        "RIN_gaussian_quasistatic":abs(expected-numerical)<1e-15,
        "fixed_frame_kernel_quadrature":abs(phase_filter(f,OMEGA,angle)-(OMEGA/2)**2*abs(target)**2)<1e-13,
        "phase_frames_basis_pi_and_2pi_agree":frame_consistency<1e-13,
        # Production grids can differ by one interval due to min(diff),
        # and therefore interpolate slightly different midpoint samples.
        "production_trajectory_replay":replay<1e-6,
        "all_requested_figures":set(map(int,result["figures"]))=={6,7,8,9,10,11,14,15},
        "sample_sd_and_sem_consistent":all(
            row[name]["sd"]>=0 and np.isclose(row[name]["sem"],row[name]["sd"]/np.sqrt(result["n_mc"]))
            for fig in result["figures"].values() for row in fig for name in ("jiang","repository")
        ),
        "finite_nonnegative":all(
            np.isfinite(row[name]["mean"]) and row[name]["mean"]>=0
            for fig in result["figures"].values() for row in fig for name in ("jiang","repository")
        ),
    }
    return {
        "all_passed":all(checks.values()),"checks":{name:bool(value) for name,value in checks.items()},
        "max_production_replay_error":replay,"sample_comparisons":len(result["production_replay"]),
    }


def _theory_curve(row, grid, bandlimited_h):
    """Evaluate the reference theory between the parameter points sampled by MC."""
    noise, angle, photons = row["noise"], row["angle"], row["photons"]
    if noise == "white_phase":
        return white_error(grid,angle,photons)
    if noise == "servo_center":
        return servo_error(SERVO_POWER,grid*RABI_HZ,angle,photons)
    if noise == "servo_power":
        return servo_error(grid,1.2e6,angle,photons)
    if noise == "bandlimited_phase":
        return np.array([bandlimited_phase_error(bandlimited_h,ratio*RABI_HZ,angle) for ratio in grid])
    if noise == "rin_sigma":
        return rin_static_error(grid,angle,photons)
    if noise == "rin_cutoff":
        return np.full_like(grid,rin_static_error(.05,angle,photons))
    raise ValueError(noise)


def _plot_samples(ax, x, rows, key, label, color, marker, floor, show_band):
    means = np.array([row[key]["mean"] for row in rows])
    if show_band:
        sigma = np.array([row[key]["sd"] for row in rows])
        # The display floor clips nonpositive lower edges on the log axis.
        upper = means+sigma
        lower = np.minimum(upper,np.maximum(means-sigma,floor))
        ax.fill_between(x,lower,upper,color=color,alpha=.15,linewidth=0)
        line = "-" if key == "jiang" else "--"
        ax.plot(x,upper,line,color=color,alpha=.38,lw=.75,label=f"{label} ±1σ")
        ax.plot(x,lower,line,color=color,alpha=.38,lw=.75)
    ax.plot(x,means,ls="none",color=color,marker=marker,ms=4.5,
            markerfacecolor=color if key == "jiang" else "none",
            label=label,zorder=4 if key == "jiang" else 5)


def plot_benchmark(result, figure_number):
    """Plot theory and sample distributions for both numerical models."""
    rows = result["figures"].get(figure_number)
    if rows is None:
        rows = result["figures"][str(figure_number)]
    panels = list(dict.fromkeys(r["panel"] for r in rows))
    fig, axes = plt.subplots(2,len(panels)//2,squeeze=False,
                            figsize=(11 if len(panels)==4 else 7.3,8.0),layout="constrained")
    is_section_vi = int(figure_number)==11
    bandlimited_h = result["parameters"]["bandlimited_h0_Hz2_per_Hz"]
    handles = {}
    for panel, ax in zip(panels,axes.ravel(order="F")):
        subset = sorted((r for r in rows if r["panel"]==panel),key=lambda r:r["x"])
        x = np.asarray([r["x"] for r in subset])
        kind=subset[0]["noise"]
        angle=subset[0]["angle"]
        photons=subset[0]["photons"]
        xlog = kind in ("servo_power","bandlimited_phase","rin_cutoff")
        grid = np.geomspace(x[0],x[-1],161) if xlog else np.linspace(x[0],x[-1],401)
        theory = _theory_curve(subset[0],grid,bandlimited_h)
        floor_data = [r["theory"] for r in subset]
        floor_data.extend(r[key]["mean"] for r in subset for key in ("jiang","repository"))
        floor = min(value for value in floor_data if value>0)/5
        theory_label = "Finite-band filter / master equation (111)" if is_section_vi else "Jiang theory"
        ax.plot(grid,theory,color="royalblue",label=theory_label)
        if is_section_vi:
            ax.plot(grid,static_gaussian_error(bandlimited_h,grid*RABI_HZ,angle),
                    color="darkgreen",label="Static Gaussian (117–120)")
            ax.plot(grid,static_detuning_error(bandlimited_h,grid*RABI_HZ,angle),
                    color="darkgreen",ls="--",alpha=.7,label="Quasistatic expansion (121)")
            if np.isclose(angle,2*np.pi):
                ax.axvline(4.5*bandlimited_h/RABI_HZ,color="darkorange",ls=":",
                           label="Narrow-band crossover (113, 121)")
        elif kind in ("rin_sigma","rin_cutoff"):
            sigma = grid if kind=="rin_sigma" else .05
            fc = .1*RABI_HZ if kind=="rin_sigma" else grid*RABI_HZ
            if kind=="rin_sigma":
                corrected = rin_bandlimited_error(1.,fc,angle,photons)*sigma**2
            else:
                corrected = np.array([rin_bandlimited_error(sigma,f,angle,photons) for f in fc])
            ax.plot(grid,corrected,color="slategray",ls="--",label="Finite-time RIN filter")
        for key,label,color,marker in [("jiang","Jiang dynamics","firebrick","o"),
                                      ("repository","GTRI model" if photons==1 else "Oxford model",
                                       "darkgreen","^")]:
            _plot_samples(ax,x,subset,key,label,color,marker,floor,not is_section_vi)
        xlabel = {
            "white_phase":r"$h_0$ (Hz$^2$/Hz) per beam",
            "servo_center":r"$f_g/(\Omega/2\pi)$",
            "servo_power":r"Phase variance $s_g$ (rad$^2$)",
            "bandlimited_phase":r"$f_c/(\Omega/2\pi)$",
            "rin_sigma":r"RMS intensity fractional variation $\sigma_I$ per beam",
            "rin_cutoff":r"$f_c/(\Omega/2\pi)$",
        }[kind]
        label = r"$\pi$" if np.isclose(angle,np.pi) else r"$2\pi$"
        ax.set(xlabel=xlabel,ylabel="Basis-state infidelity",yscale="log",title=f"({panel}) {label}")
        if xlog:
            ax.set_xscale("log")
        if not is_section_vi:
            ax.set_ylim(bottom=floor)
        ax.grid(alpha=.2,which="both")
        artists, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels,artists))
    fig.legend(handles.values(),handles.keys(),loc="outside lower center",
               ncol=2 if is_section_vi else 3,fontsize=8)
    fig.suptitle(f"Jiang et al. Fig. {figure_number} · {result['n_mc']} trajectories per point")
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-mc",type=int,default=256)
    parser.add_argument("--output",type=Path,default=HERE/"jiang_benchmark_results.json")
    args=parser.parse_args()
    report=run_benchmark(args.n_mc)
    report["verification"]=verify_benchmark(report)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report["verification"],indent=2),flush=True)
    if not report["verification"]["all_passed"]:
        raise SystemExit(1)
