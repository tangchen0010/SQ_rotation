"""Fit measured spectra and drive the production single-ion rotation model."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
GATES = HERE.parent
DATA = GATES / 'data'
CHAO_DATA = DATA / 'chao_2024_fig7_phase_noise.csv'
CHAO_LABELS = {
    'free_running': 'Chao Fig. 7 free-running',
    'feedback': 'Chao Fig. 7 feedback',
    'feedback_feedforward': 'Chao Fig. 7 FB+FF',
}
HIFI_LABELS = {'lock': 'hifi 729 lock', 'unlock': 'hifi 729 unlock'}
BASELINE_STEP_S = 20e-9


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


noise = load_module('measured_sq_spectra', GATES / 'GTRI/noise_model.py')
hifi = load_module('measured_sq_hifi_loader', GATES / 'hifi_729_noise.py')


@dataclass
class JiangPhaseFit:
    white_hz: float
    bumps: list
    log_rms_db: float
    bic: float
    frequency_min_hz: float
    frequency_max_hz: float

    def frequency_psd_two_sided(self, f):
        f = np.asarray(f)
        spectrum = np.full_like(f, self.white_hz, dtype=float)
        for bump in self.bumps:
            h, center, sigma = bump['height_hz'], bump['center_hz'], bump['sigma_hz']
            spectrum += h * (np.exp(-.5*((f-center)/sigma)**2) +
                             np.exp(-.5*((f+center)/sigma)**2))
        return spectrum

    def phase_psd_one_sided(self, f):
        return 2*self.frequency_psd_two_sided(f)/np.asarray(f)**2


def fit_phase(spectrum):
    """Jiang Eq. (39), on the measured support with equal log-frequency weight."""
    first, last = spectrum.frequency_hz[[0, -1]]
    f = np.geomspace(first, last, 450)
    if spectrum.metadata.get('fiber_delay_calibrated'):
        f = f[hifi.delay_valid(f)]
    observed = spectrum.evaluate(f)*f*f/2
    target = np.log(observed)
    low_power = observed.min()/100
    high_power = observed.max()*100

    def params(log_params):
        p = np.exp(log_params)
        bumps = [{'height_hz': h, 'center_hz': center, 'sigma_hz': sigma,
                  'narrow_bump_s_g': np.sqrt(8*np.pi)*sigma*h/center**2}
                 for h, center, sigma in p[1:].reshape(-1, 3)]
        return JiangPhaseFit(p[0], sorted(bumps, key=lambda b: b['center_hz']),
                             0., 0., first, last)

    def resid(log_params):
        return np.log(params(log_params).frequency_psd_two_sided(f))-target

    # Use geographically separated seeds as well as the highest narrow peaks.
    peaks, info = find_peaks(target, prominence=.6, distance=14)
    prominent = peaks[np.argsort(info['prominences'])[-5:]]
    centers = np.unique(np.r_[f[prominent], np.geomspace(first*1.2, last/1.2, 6)])
    candidates = []
    for count in (0, 1, 2):
        best = None
        lo = np.log([low_power]+[low_power, first, first/4]*count)
        hi = np.log([high_power]+[high_power, last, last]*count)
        for start_centers in combinations(centers, count):
            guess = [np.exp(np.median(target))]
            for center in start_centers:
                guess.extend([np.interp(center, f, observed), center, .18*center])
            guess = np.clip(np.log(guess), lo+1e-9, hi-1e-9)
            result = least_squares(resid, guess, bounds=(lo,hi), max_nfev=300)
            if best is None or result.cost < best.cost:
                best = result
        fit = params(best.x)
        mse = np.mean(best.fun**2)
        fit.log_rms_db = 10/np.log(10)*np.sqrt(mse)
        fit.bic = len(f)*np.log(mse) + len(best.x)*np.log(len(f))
        candidates.append(fit)
    return min(candidates, key=lambda candidate: candidate.bic)


def white_rin_fit(spectrum):
    """Match Jiang Eq. (138) band-limited white variance and second moment."""
    f, s = spectrum.frequency_hz, spectrum.psd
    variance = spectrum.variance
    second = np.trapezoid(f*f*s, f)
    cutoff = np.sqrt(3*second/variance)
    return {'variance':variance, 'h_I_two_sided_per_Hz':variance/(2*cutoff),
            'f_c_Hz':cutoff, 'effective_model':'Eq. (138), variance and second spectral moment matched'}


def rectangular_fourier(f, duration):
    return duration*np.exp(1j*np.pi*f*duration)*np.sinc(f*duration)


def filter_errors(f, psd, omega, angle, component, intensity_factor):
    """Fixed ion frame, one-sided PSD, initial Z eigenstate and Haar average."""
    duration = angle/omega
    if component == 'phase':
        carrier = omega/(2*np.pi)
        plus = rectangular_fourier(f+carrier, duration)
        minus = rectangular_fourier(f-carrier, duration)
        cosine, sine = (plus+minus)/2, (plus-minus)/(2j)
        z_kernel = abs(cosine)**2
        haar_kernel = (abs(cosine)**2 + abs(sine)**2)*2/3
        coupling = omega/2
    elif component == 'rin':
        z_kernel = abs(rectangular_fourier(f, duration))**2
        haar_kernel = z_kernel*2/3
        coupling = omega*intensity_factor/2
    else:
        raise ValueError(component)
    return (coupling**2*np.trapezoid(psd*z_kernel, f),
            coupling**2*np.trapezoid(psd*haar_kernel, f))


def measured_inputs():
    paths = {
        'Oxford': [('phase','Alice lock','alice lock.csv'), ('phase','Alice unlock','alice unlock.csv'),
                   ('rin','393 in-loop','393_inloop_on.csv')],
        'GTRI': [('phase','729 lock proxy','tr_dat0011.csv'), ('phase','729 unlock proxy','tr_dat0012.csv'),
                 ('rin','729 intensity on','729_on_1.70_0.05_0.001.csv'),
                 ('rin','729 intensity off','729_off.csv'),
                 ('rin','393 proxy in Bell simulation','393_inloop_on.csv')],
    }
    spectra = {scheme: [(component,label,noise.load_spectrum(DATA/name))
                        for component,label,name in entries] for scheme,entries in paths.items()}
    spectra['GTRI'].extend(('phase', spectrum.name, spectrum)
                           for spectrum in hifi_measured_inputs().values())
    return spectra


@lru_cache(maxsize=1)
def hifi_measured_inputs():
    """One-sided optical phase PSD from the calibrated 729 nm delay traces."""
    spectra = {}
    for condition, label in HIFI_LABELS.items():
        frequency, level = hifi.load_phase_trace(condition)
        spectra[condition] = noise.NoiseSpectrum(
            frequency, 2*np.power(10., level/10), 'phase', label,
            str(hifi.SOURCE_FILES[condition]),
            {'fiber_delay_calibrated': True, 'delay_s': hifi.DELAY_S},
        )
    return spectra


@lru_cache(maxsize=1)
def chao_measured_inputs():
    """Convert the digitized SSB level to one-sided phase PSD in rad²/Hz."""
    samples = np.genfromtxt(CHAO_DATA, delimiter=',', names=True, dtype=None, encoding='utf-8-sig')
    if set(samples['condition']) != CHAO_LABELS.keys():
        raise ValueError(f'Unexpected Fig. 7 trace names in {CHAO_DATA.name}')
    spectra = {}
    for condition, label in CHAO_LABELS.items():
        trace = samples[samples['condition'] == condition]
        f = trace['offset_frequency_hz']
        level = trace['ssb_phase_noise_db_rad2_per_hz']
        if len(f) < 2 or not np.all(np.isfinite(level)) or not np.all(np.diff(f) > 0):
            raise ValueError(f'Invalid Fig. 7 samples for {condition}')
        spectra[condition] = noise.NoiseSpectrum(
            f, 2*np.power(10., level/10), 'phase', label, str(CHAO_DATA),
            {'provenance': 'Chao et al. Fig. 7, digitized 1012 nm SSB phase noise',
             'application': 'GTRI 729 nm phase-noise proxy'},
        )
    return spectra


@lru_cache(maxsize=2)
def physical_settings(scheme):
    folder = GATES / ('oxford' if scheme == 'Oxford' else 'GTRI')
    dynamics = load_module(f'measured_sq_{scheme.lower()}_dynamics', folder/'gate_dynamics.py')
    record = json.loads((folder/'results/noise_mc_continuous.json').read_text(encoding='utf8'))
    config = dynamics.GateConfig(**record['fingerprint']['config'])
    omega = float(np.asarray(config.omega_single_rad_s).reshape(-1)[0])
    pulses = {}
    for segment in dynamics.build_sequence(config, 1):
        if segment.kind == 'sq':
            angle, axis = segment.angles_rad[0], segment.phases_rad[0]
            pulses[(angle,axis)] = (angle,axis)
    return dynamics, config, omega, tuple(pulses.values())


def pulse_trajectory_errors(dynamics, config, omega, angle, axis, spectrum, component,
                            n_mc=512, n_frequency=512, seed=63129, dt=BASELINE_STEP_S):
    """Evaluate the exact model used in the Bell simulation on one addressed ion."""
    duration = angle/omega
    segment = dynamics.Segment(0, 'isolated SQ rotation', 'sq', 0., duration,
                               (angle,0.), (axis,0.))
    target = dynamics.rotation(angle, axis)
    errors = np.empty((n_mc,2))
    for trial in range(n_mc):
        trace = noise.generate_segment_noise(
            duration, dt_s=dt, seed=np.random.SeedSequence([seed,trial]),
            n_frequency=n_frequency, **{component:spectrum},
        )
        unitary = dynamics.single_qubit_unitary(
            config,segment,trace,component='phase' if component=='phase' else 'amplitude',
            max_dt_s=dt,
        )[::2,::2]  # U_1 tensor I_2 block with ion 2 fixed in |up>.
        residual = target.conj().T@unitary
        errors[trial] = abs(residual[0,1])**2, 2/3*(abs(residual[0,1])**2+residual[0,0].imag**2)
    return errors


def run_measured(n_mc=512, n_frequency=512, seed=63129):
    """Calculate theory and propagate production models for actual SQ commands."""
    rows, spectra = [], []
    for scheme, entries in measured_inputs().items():
        dynamics, config, omega, pulses = physical_settings(scheme)
        intensity_factor = 1. if scheme == 'Oxford' else .5
        for component,label,spectrum in entries:
            f = spectrum.frequency_hz
            fit = fit_phase(spectrum) if component == 'phase' else white_rin_fit(spectrum)
            measured_f = np.unique(np.r_[f, np.linspace(f[0],f[-1],16001)])
            measured_psd = np.interp(measured_f,f,spectrum.psd)
            if component == 'phase':
                fit_f = np.geomspace(f[0],f[-1],16001)
                fit_psd = fit.phase_psd_one_sided(fit_f)
                fit_info = asdict(fit)
            else:
                fc = fit['f_c_Hz']
                fit_f = np.linspace(0.,fc,16001)
                fit_psd = np.full_like(fit_f,2*fit['h_I_two_sided_per_Hz'])
                fit_info = fit
            spectra.append({'scheme':scheme, 'label':label, 'component':component,
                            'source':Path(spectrum.source).name, 'rms':spectrum.rms,
                            'fit':fit_info, 'support_hz':f[[0,-1]].tolist(),
                            'fit_variance':float(np.trapezoid(fit_psd,fit_f))})
            for angle, axis in pulses:
                direct = filter_errors(measured_f, measured_psd, omega, angle, component, intensity_factor)
                fitted = filter_errors(fit_f, fit_psd, omega, angle, component, intensity_factor)
                errors = pulse_trajectory_errors(
                    dynamics, config, omega, angle, axis, spectrum, component,
                    n_mc=n_mc, n_frequency=n_frequency, seed=seed,
                )
                result = {
                    'scheme':scheme, 'source':Path(spectrum.source).name, 'label':label, 'component':component,
                    'angle_over_pi':angle/np.pi, 'axis':'Y' if abs(axis)>1e-8 else 'X',
                    'omega_over_2pi_Hz':omega/(2*np.pi), 'duration_us':1e6*angle/omega, 'n_mc':n_mc,
                }
                for j, metric in enumerate(('z','haar')):
                    result.update({f'{metric}_fit':fitted[j], f'{metric}_raw_filter':direct[j],
                                   f'{metric}_MC':float(errors[:,j].mean()),
                                   f'{metric}_SEM':float(errors[:,j].std(ddof=1)/np.sqrt(n_mc))})
                if component == 'rin':
                    result['jiang_quasistatic_z'] = (angle*intensity_factor)**2*spectrum.variance/4
                rows.append(result)
            print(f'{scheme} {label}: completed {len(pulses)} rotations',flush=True)
    return {'rows':rows, 'spectra':spectra,
            'settings':{'n_mc':n_mc, 'n_frequency':n_frequency, 'seed':seed,
                        'baseline_step_ns':BASELINE_STEP_S*1e9},
            'noise': 'Exact fixed ion frame evolution. Phase spectra already describe the effective drive phase.'}


def reference_frame_check():
    """Check endpoint transforms on finite-angle pulses against the live kernels."""
    rows = []
    for scheme in ('Oxford','GTRI'):
        dynamics, config, omega, pulses = physical_settings(scheme)
        for angle, axis in pulses:
            duration = angle/omega
            frequency = 2*np.pi*240e3
            phase = lambda t: .2+.13*np.cos(frequency*t+.4)
            phase_dot = lambda t: -.13*frequency*np.sin(frequency*t+.4)
            w = lambda t: np.diag(np.exp(1j*np.array([1.,-1.])*phase(t)/2))
            equivariant = omega/2*(np.cos(axis)*dynamics.X+np.sin(axis)*dynamics.Y)

            def propagate(hamiltonian):
                solution = solve_ivp(lambda t,u: (-1j*hamiltonian(t)@u.reshape(2,2)).ravel(),
                                     (0.,duration), np.eye(2,dtype=complex).ravel(),
                                     method='DOP853', rtol=1e-11, atol=1e-13)
                assert solution.success
                return solution.y[:,-1].reshape(2,2)

            lab = propagate(lambda t: w(t)@equivariant@w(t).conj().T)
            follows_phase = propagate(lambda t: equivariant+phase_dot(t)*dynamics.Z/2)
            restored = w(duration)@follows_phase@w(0.).conj().T
            time = np.linspace(0,duration,int(np.ceil(duration/10e-9))+1)
            trace = noise.SegmentNoise(time,np.ones_like(time),phase(time),
                                       np.zeros_like(time),np.zeros_like(time))
            seg = dynamics.Segment(0,'phase-frame check','sq',0.,duration,(angle,0.),(axis,0.))
            live = dynamics.single_qubit_unitary(config,seg,trace,component='phase',max_dt_s=10e-9)[::2,::2]
            frame_difference = np.linalg.norm(restored-lab)
            model_difference = np.linalg.norm(live-lab)
            assert frame_difference<1e-9 and model_difference<3e-5
            rows.append({'scheme':scheme,'angle_over_pi':angle/np.pi,
                         'after_endpoint_transform_error':frame_difference,'production_10ns_error':model_difference,
                         'without_endpoint_transform_difference':np.linalg.norm(follows_phase-lab)})
    return rows


def phase_strength_diagnostic(n_mc=768, seed=312455):
    """Distinguish nonlinear noise response from a frame or PSD normalization error."""
    dynamics, config, omega, _ = physical_settings('GTRI')
    spectrum = noise.load_spectrum(DATA/'tr_dat0011.csv')
    frequency = np.unique(np.r_[spectrum.frequency_hz, np.geomspace(1e3,1e6,16001)])
    raw_psd = np.interp(frequency,spectrum.frequency_hz,spectrum.psd)
    filter_z = filter_errors(frequency,raw_psd,omega,np.pi,'phase',.5)[0]
    rows = []
    for scale, dt in ((.125,20e-9), (.25,20e-9), (.5,20e-9), (1.,20e-9), (1.,10e-9)):
        scaled = spectrum.transformed(lambda f:np.full_like(f,scale**2),'calibrated phase PSD × a²')
        values = pulse_trajectory_errors(dynamics,config,omega,np.pi,np.pi/2,scaled,'phase',
                                         n_mc=n_mc,seed=seed,dt=dt)[:,0]
        rows.append({'phase_rms_scale':scale,'dt_ns':dt*1e9,'n_mc':n_mc,
                     'theory':filter_z*scale**2,'MC':float(values.mean()),
                     'SEM':float(values.std(ddof=1)/np.sqrt(n_mc)),
                     'MC_over_filter':float(values.mean()/(filter_z*scale**2))})
    assert abs(rows[0]['MC']-rows[0]['theory']) < 4*rows[0]['SEM']
    assert abs(rows[-1]['MC']-rows[-2]['MC']) < .15*rows[-1]['SEM']
    return rows


def oxford_sq_stark_audit():
    """Test the differential Stark coefficient at the SQ polarization setting."""
    folder = GATES/'oxford'
    sys.path.insert(0,str(folder))
    try:
        audit = load_module('measured_sq_oxford_stark',folder/'verify_oxford_dc.py')
        optics = audit.optics
        p = optics.paper_working_point()
        rows = []
        for beam, eps in [('r',np.array([0.,0.,1.])),('b',np.array([1.,0.,0.]))]:
            shift = optics.single_beam_stark_matrix(eps,p,beam)
            sequential = audit.finite_denominator_shifts(eps,p,beam)
            d = (shift[0,0]-shift[1,1]).real/(2*np.pi)
            assert abs(d)<1e-8
            rows.append({'beam':beam,'linear_polarization':eps.tolist(),
                         'common_denominator_differential_Hz':d,
                         'finite_denominator_differential_Hz':sequential['differential_Hz']})
    finally:
        sys.path.pop(0)
    return rows


def save_result(result):
    filename = HERE/'measured_sq_results.json'
    result['source_sha256'] = source_hashes()
    filename.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    return filename


def source_hashes():
    paths = [Path(__file__), Path(hifi.__file__)]
    for scheme in ('oxford','GTRI'):
        paths.extend(GATES/scheme/name for name in
                     ('gate_dynamics.py','results/noise_mc_continuous.json'))
    paths.extend([GATES/'GTRI/noise_model.py', GATES/'oxford/parameters.py',
                  GATES/'oxford/verify_oxford_dc.py'])
    paths.extend(Path(s.source) for entries in measured_inputs().values() for _,_,s in entries)
    return {p.relative_to(GATES).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def load_result():
    result = json.loads((HERE/'measured_sq_results.json').read_text(encoding='utf8'))
    if result['source_sha256'] != source_hashes():
        raise ValueError('The measured SQ cache must be regenerated after a source or data change')
    return result


def compute_result():
    result = run_measured()
    result['reference_frame_check'] = reference_frame_check()
    result['GTRI_729_locked_pi_phase_strength_check'] = phase_strength_diagnostic()
    result['Oxford_SQ_Stark_audit'] = oxford_sq_stark_audit()
    save_result(result)
    return result


if __name__ == '__main__':
    compute_result()
