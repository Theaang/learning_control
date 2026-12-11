from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class Clock:
    step_ms: int = 5
    go_ms: int = 250
    end_ms: int = 1250
    tau_ms: float = 120.0

    @property
    def times(self):
        return np.arange(0, self.end_ms + self.step_ms, self.step_ms)

    @property
    def ratio(self):
        return self.step_ms / self.tau_ms

@dataclass(frozen=True)
class Competition:
    background: float = 0.55
    score_gain: float = 0.04
    self_excitation: float = 0.55
    inhibition: float = 0.8
    sigma: float = 0.18
    threshold: float = 0.96

    @property
    def initial_rate(self):
        return self.background / (1 - self.self_excitation + self.inhibition)

    @property
    def connectivity(self):
        return np.array([[self.self_excitation, -self.inhibition], [-self.inhibition, self.self_excitation]])
CLOCK = Clock()
CIRCUIT = Competition()
N_DRAWS = 20
WINDOW = (100, 175)
WTA, LINEAR, FROZEN = ('Recurrent WTA', 'Linear accumulator', 'Frozen evidence')

def side_order(episodes, raw):
    on_right = episodes.positions[:, :, 0] > 0
    left_slot = on_right[:, 0].astype(int)
    order = np.stack((left_slot, 1 - left_slot), axis=1)
    logits = np.take_along_axis(raw, order, axis=1)
    target_side = on_right[np.arange(len(episodes)), episodes.target_index].astype(int)
    return (logits, target_side, order)

def cue_current(raw):
    centered = raw - raw.mean(axis=1, keepdims=True)
    return CIRCUIT.score_gain * centered

def drift(rates, current):
    return np.maximum(0, rates @ CIRCUIT.connectivity.T + CIRCUIT.background + current) - rates

def noise_draws(seed, n_trials, draws=N_DRAWS, clock=CLOCK):
    rng = np.random.default_rng(seed)
    n_steps = len(clock.times) - 1
    return rng.standard_normal((n_steps, n_trials * draws, 2), dtype=np.float32)

def recurrent_trace(current, noise, *, clock=CLOCK, sigma=CIRCUIT.sigma):
    times = clock.times
    trace = np.empty((len(times), len(current), 2), dtype=np.float32)
    trace[0] = CIRCUIT.initial_rate
    diffusion = sigma * np.sqrt(clock.ratio)
    for t, innovation in enumerate(noise):
        previous = trace[t]
        trace[t + 1] = np.maximum(0, previous + clock.ratio * drift(previous, current) + diffusion * innovation)
    return trace

def component_noise(noise, clock=CLOCK):
    difference = (noise[:, :, 0] - noise[:, :, 1]) / np.sqrt(2.0)
    zero = np.zeros((1, difference.shape[1]), dtype=np.float32)
    return np.sqrt(clock.ratio) * np.concatenate((zero, np.cumsum(difference, axis=0)), axis=0)

def linear_trace(current, diffusion, scale, sigma, clock=CLOCK):
    signed_current = current[:, 0] - current[:, 1]
    return scale * (clock.times[:, None] / clock.tau_ms) * signed_current[None, :] + sigma * diffusion

@dataclass(frozen=True)
class Decision:
    side: np.ndarray
    rt: np.ndarray
    eligible_at_go: np.ndarray

def first_crossing(strength, side, bound, *, clock=CLOCK, go=None):
    go = clock.go_ms if go is None else go
    at_go = int(np.searchsorted(clock.times, go))
    crossed = strength[at_go:] >= bound
    responded = crossed.any(axis=0)
    time_index = at_go + crossed.argmax(axis=0)
    choices = np.where(responded, side[time_index, np.arange(len(time_index))], -1)
    rt = np.where(responded, clock.times[time_index] - go, clock.end_ms - go)
    return Decision(choices, rt, crossed[0].copy())

def pool_decision(trace, *, threshold=CIRCUIT.threshold, clock=CLOCK, go=None):
    return first_crossing(trace.max(axis=2), (trace[:, :, 1] > trace[:, :, 0]).astype(np.int8), threshold, clock=clock, go=go)

def control_decision(trace, *, clock=CLOCK, go=None):
    return first_crossing(np.abs(trace), (trace < 0).astype(np.int8), 0.5, clock=clock, go=go)

def basic_observables(report, target):
    observed = report.side >= 0
    correct = report.side == target
    return dict(accuracy=correct[observed].mean() if observed.any() else np.nan, success=correct.mean(), response=observed.mean(), rt=np.median(report.rt), go_ready=report.eligible_at_go.mean())

def fixed_points(current):
    values = []
    current = np.asarray(current, dtype=np.float64)
    total_input = current + CIRCUIT.background
    connectivity = CIRCUIT.connectivity
    eye = np.eye(2)
    for active in ((False, False), (True, False), (False, True), (True, True)):
        jacobian = np.diag(active) @ connectivity - eye
        rate = np.linalg.solve(-jacobian, np.asarray(active) * total_input)
        threshold_input = connectivity @ rate + total_input
        if np.all(rate >= -1e-10) and tuple(threshold_input > 0) == active:
            eigenvalues = np.linalg.eigvals(jacobian) / (CLOCK.tau_ms / 1000)
            stability = 'Stable' if eigenvalues.real.max() < 0 else 'Unstable'
            values.append((rate, eigenvalues, stability))
    return values

