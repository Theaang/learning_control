from itertools import product

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import binom, norm

from .dynamics import CIRCUIT as circuit, CLOCK, cue_current, drift, fixed_points, side_order
from .association import N_FEEDBACK, SEEDS, fit_association

dt, tau = CLOCK.step_ms, CLOCK.tau_ms
base_a, base_b = circuit.self_excitation, circuit.inhibition
s_reference = 2 * circuit.initial_rate
grid_draws, grid_seed = 768, 37013

def two_components(difference, common):
    difference, common = np.broadcast_arrays(difference, common)
    return np.stack(((common + difference) / 2, (common - difference) / 2), axis=-1)

def cue_envelope(t, length, shape):
    if shape == 'Square':
        return (t < length).astype(float)
    if shape == 'Ramp, equal area':
        on = t < length
        return np.where(on, (t + dt / 2) * 2 / length, 0.0)
    raise ValueError(shape)

def wta37(initial, cue, a=base_a, b=base_b, *, sigma=circuit.sigma, draws=256, seed=37013, deadline=750, go=250, retain=False, innovations=None, common_noise=True):
    """Cue can be a fixed C×1×2 input or a function of step returning C×D×2 inputs.
    Initial states are C×2; recurrence and report gates may vary across cases or draws.
    """
    initial = np.asarray(initial, dtype=np.float32)
    count, steps = (len(initial), deadline // dt)
    rates = np.broadcast_to(initial[:, None, :], (count, draws, 2)).copy()
    a = np.asarray(a, dtype=np.float32).reshape(-1, 1, 1)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 1, 1)
    gate = np.broadcast_to(go, (count, draws))
    event = np.full((2, count, draws), -1, np.int8)
    onset = np.full((2, count, draws), -1, np.int16)
    clips = np.zeros(count, dtype=int)
    active = np.ones((count, draws), dtype=bool)
    trace = np.empty((steps + 1, count, draws, 2), np.float32) if retain else None
    pre_summary = np.zeros((count, draws, 2), dtype=np.float32)
    rng = np.random.default_rng(seed)
    diffusion = sigma * np.sqrt(dt / tau)
    for k in range(steps + 1):
        now = k * dt
        if retain:
            trace[k] = rates
        if 100 <= now <= 175:
            pre_summary += rates / 16
        winner = (rates[..., 1] > rates[..., 0]).astype(np.int8)
        valid = np.max(rates, axis=-1) >= circuit.threshold
        for which, new in enumerate((valid & (event[0] < 0), valid & (event[1] < 0) & (now >= gate))):
            event[which][new] = winner[new]
            onset[which][new] = k
        if k == steps:
            break
        current = cue(k) if callable(cue) else cue
        raw = a * rates - b * rates[..., ::-1] + circuit.background + current
        noise_shape = (draws, 2) if common_noise else rates.shape
        noise = rng.standard_normal(noise_shape, dtype=np.float32) if innovations is None else innovations[k]
        update = rates + dt / tau * (np.maximum(0, raw) - rates) + diffusion * noise
        active &= (raw > 0).all(-1) & (update > 0).all(-1)
        clips += (raw <= 0).any(-1).sum(-1)
        rates = np.maximum(0, update)
    return {'event': event, 'step': onset, 'activity': pre_summary, 'state': rates, 'all active': active, 'relu visits': clips, 'trace': trace, 'go': gate}

def map37(bias, drive, settings, *, draws=grid_draws, seed=grid_seed, retain=False):
    horizon = settings.get('deadline', 750)
    duration = settings.get('duration', 750)
    gain = settings.get('amplify', 0.0) / 2
    start = two_components(np.asarray(bias), settings.get('common', s_reference))
    input_amplitude = two_components(np.asarray(drive), 0.0)[:, None, :].astype(np.float32)
    envelope = cue_envelope(np.arange(0, horizon, dt), duration, settings.get('shape', 'Square'))
    return wta37(start, lambda step: envelope[step] * input_amplitude, base_a + gain, base_b + gain, sigma=settings.get('sigma', circuit.sigma), go=settings.get('go', 250), deadline=horizon, draws=draws, seed=seed, retain=retain)


def phase_inputs():
    probes, _, novel, _ = fit_association(SEEDS[0])
    _, target, order = side_order(probes["Novel"], novel[0])
    trial = np.flatnonzero(target == 0)[0]
    return cue_current(novel[[0,N_FEEDBACK],trial][:,order[trial]])


def phase_portraits():
    inputs = phase_inputs()
    equilibria = [fixed_points(current) for current in inputs]
    max_rate = max(r.max() for points in equilibria for r, _, _ in points)
    grid_step = .5
    limit = grid_step * np.ceil(max_rate/grid_step)
    # Sample target-favoring, moderately foil-favoring, and strongly foil-favoring states.
    starts = np.array([[.6,.3],[.3,.6],[.3,1.2]])
    portraits = []
    for current, equilibria_one in zip(inputs, equilibria):
        saddle, = [r for r, eigenvalues, _ in equilibria_one if eigenvalues.min() < 0 < eigenvalues.max()]
        stable_points = [r for r, _, status in equilibria_one if status == "Stable"]
        field = lambda t, rates: drift(rates, current)

        def edge(axis, value):
            def event(t, rates):
                return rates[axis]-value
            event.terminal = True
            return event

        _, basis = np.linalg.eigh(circuit.connectivity-np.eye(2))
        stable_direction = basis[:,0]*np.sign(basis[:,0].sum())
        events = [edge(axis,value) for axis,value in product(range(2),(0,limit))]
        branches = [solve_ivp(lambda t,r: -field(t,r),(0,35),saddle+sign*.001*stable_direction,
                    events=events,rtol=2e-10,atol=1e-11,max_step=.025).y.T for sign in (-1,1)]
        boundary = np.vstack((branches[0][::-1],saddle,branches[1]))
        paths = [solve_ivp(field,(0,34),start,t_eval=np.linspace(0,34,500),
                         rtol=3e-9,atol=1e-10).y for start in starts]
        portraits.append((current, saddle, stable_points, boundary, paths, limit))
    return portraits


def selection_landscapes(draws=grid_draws):
    bias = np.linspace(-.70,.70,29)
    drive = np.linspace(-.12,.60,37)
    matched_drive = np.flatnonzero(np.isclose(drive,.12))[0]
    reference_k = base_a + base_b - 1
    gains = np.array([.10, .35, .60])
    results = {"bias":bias,"drive":drive,"k":gains}
    for i,k in enumerate(gains):
        probability = []
        for cue in drive:
            run = map37(bias,np.full_like(bias,cue),{"amplify":k-reference_k},draws=draws)
            correct = run["event"][0] == 0
            probability.append(correct.mean(-1))
            if np.isclose(cue,drive[matched_drive]):
                counts = correct.sum(-1)
                times = [row[mask]*dt for row,mask in zip(run["step"][0],correct)]
        surface = np.stack(probability)
        p = surface[matched_drive]
        z = norm.ppf(.975)
        divisor = 1+z*z/draws
        center = (p+z*z/(2*draws))/divisor
        radius = z*np.sqrt(p*(1-p)/draws+z*z/(4*draws*draws))/divisor
        interval_p = np.stack([np.maximum(center-radius,0),np.minimum(center+radius,1)])
        medians = [np.median(v) if len(v) else np.nan for v in times]
        interval_rt = []
        for trial_times in times:
            n = len(trial_times)
            rank = int(binom.ppf(.025,n,.5)) if n else 0
            interval_rt.append(np.sort(trial_times)[[rank,n-rank-1]] if n else [np.nan,np.nan])
        metrics = ("surface","choice","choice_ci","median","time_ci","n_correct")
        values = (surface,p,interval_p,np.array(medians),np.array(interval_rt).T,counts)
        results.update({f"{i}/{name}":value for name,value in zip(metrics,values)})
    return results

