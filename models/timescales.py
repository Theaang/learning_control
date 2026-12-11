from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .association import BUDGETS, SEEDS, N_FEEDBACK, fit_association, lateralized
from .dynamics import (CLOCK, WINDOW, N_DRAWS, WTA, LINEAR, side_order, cue_current,
    noise_draws, recurrent_trace, component_noise, linear_trace, pool_decision, control_decision, basic_observables)

SELECTION_PROBES = ("Novel", "Mixed novel", "Mixed familiar", "Familiar")

T50_METRICS = ('accuracy', 'spatial', 'rt')
T50_MODELS = (WTA, LINEAR)

def score_feedback(seed, probe, episode, logits, calibration):
    linear_scale, linear_sigma, activity_scale = calibration
    seed_position = tuple(SEEDS).index(seed)
    probe_index = SELECTION_PROBES.index(probe)
    noise = noise_draws(18450 + 20 * seed_position + probe_index, len(episode))
    diffusion = component_noise(noise)
    early = (CLOCK.times >= WINDOW[0]) & (CLOCK.times <= WINDOW[1])
    _, target, order = side_order(episode, logits[0])
    target = np.repeat(target, N_DRAWS)
    direction = 1 - 2 * target
    n = len(target)
    curves = {method: np.empty((len(logits), len(T50_METRICS))) for method in T50_MODELS}
    batch_ages = 6
    shared_noise = np.tile(noise, (1, batch_ages, 1))
    shared_diffusion = np.tile(diffusion, (1, batch_ages))
    for start in range(0, len(logits), batch_ages):
        block = logits[start:start + batch_ages]
        batch = len(block)
        ordered = np.take_along_axis(block, order[None], axis=2)
        inputs = np.repeat(cue_current(ordered.reshape(-1, 2)), N_DRAWS, axis=0)
        trace = recurrent_trace(inputs, shared_noise[:, :batch * n])
        state = linear_trace(inputs, shared_diffusion[:, :batch * n], linear_scale, linear_sigma)
        for method, model_trace, decision in ((WTA, trace, pool_decision), (LINEAR, state, control_decision)):
            report = decision(model_trace)
            report_side = report.side.reshape(batch, n)
            responded = report_side >= 0
            accuracy = (report_side == target).sum(axis=1) / responded.sum(axis=1)
            if method == WTA:
                signal = trace[early, :, 0] - trace[early, :, 1]
            else:
                signal = activity_scale * state[early]
            spatial = (signal.reshape(sum(early), batch, n) * direction).mean(axis=2, dtype=np.float64).mean(axis=0)
            rt = np.median(report.rt.reshape(batch, n), axis=1)
            curves[method][start:start + batch] = np.column_stack((accuracy, spatial, rt))
    return (seed, probe, curves)

def first_interpolated_crossing(ages, progress, level):
    hits = np.flatnonzero(np.isfinite(progress) & (progress >= level))
    if not len(hits):
        return np.inf
    j = hits[0]
    if j == 0:
        return float(ages[0])
    below, above = progress[j - 1:j + 1]
    weight = (level - below) / (above - below)
    return float(ages[j - 1] + weight * (ages[j] - ages[j - 1]))


@lru_cache(maxsize=1)
def calibrate_linear():
    probes, logits, _, _ = fit_association(9410, development=True, novel=False)
    scores, targets, _ = side_order(probes["Familiar"], logits[0])
    current = np.repeat(cue_current(scores), N_DRAWS, axis=0)
    target = np.repeat(targets, N_DRAWS)
    noise = noise_draws(18_041, len(targets))
    rate = recurrent_trace(current, noise)
    reference = basic_observables(pool_decision(rate), target)
    diffusion = component_noise(noise)

    def loss(summary):
        return (((summary["accuracy"]-reference["accuracy"])/.025)**2
                + ((summary["rt"]-reference["rt"])/20)**2
                + .25*((summary["go_ready"]-reference["go_ready"])/.12)**2
                + .25*((summary["response"]-reference["response"])/.025)**2)

    _, scale, sigma = min(
        (loss(basic_observables(control_decision(linear_trace(current,diffusion,k,v)),target)), k, v)
        for k in np.linspace(.35, 1.35, 17) for v in np.linspace(.035, .36, 15)
    )
    linear = linear_trace(current, diffusion, scale, sigma)
    early = (CLOCK.times >= WINDOW[0]) & (CLOCK.times <= WINDOW[1])
    reference_axes = (rate[early,:,0]-rate[early,:,1]) @ (1-2*target)
    linear_axes = linear[early] @ (1-2*target)
    return scale, sigma, (reference_axes @ linear_axes) / (linear_axes @ linear_axes)


def learning_timescales(seeds=SEEDS):
    calibration = calibrate_linear()

    def measure(lineage):
        seed, (probes, familiar, novel, _) = lineage
        _, _, baseline = score_feedback(seed, "Familiar", probes["Familiar"], familiar, calibration)
        _, _, learned = score_feedback(seed, "Novel", probes["Novel"], novel, calibration)
        return seed, baseline, learned

    histories = [(seed, fit_association(seed)) for seed in seeds]
    readouts, crossings = [], []
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=3) as pool:
        for seed, baseline, learned in pool.map(measure, histories):
            for model, raw in learned.items():
                names = ("Conditional", "Spatial", "Censored")
                reference = baseline[model][0]
                normalized = (raw-raw[0])/(reference-raw[0])
                readouts.append(dict(Seed=seed, Model=model, Group="Familiar", Age=0, **dict(zip(names, reference))))
                readouts.extend(dict(Seed=seed, Model=model, Group="Novel", Age=age, **dict(zip(names, raw[age])))
                                for age in BUDGETS)
                for name, curve in zip(names, normalized.T):
                    crossings.append((seed,model,name,first_interpolated_crossing(np.arange(N_FEEDBACK+1),curve,.5)))
    half = pd.DataFrame(crossings, columns=["Seed","Model","Metric","Feedback trials"])
    return pd.DataFrame(readouts), half.groupby(["Model","Metric"],as_index=False)["Feedback trials"].median()

