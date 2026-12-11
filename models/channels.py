from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .regulation import (F, GO, h, dt, tau, cir, kd, ks, MEM_SEEDS, CORE_SEEDS,
                         ALPHA_LIMIT, LOG_GAIN_LIMIT, trial_batch, innovations, regime_masks, SCENES,
                         combine, n_steps, observations, step_features, meta37)
from .dynamics import CIRCUIT, component_noise
from .association import donor_memories, initialize_memories


linear_drift = meta37["N18 linear"]["drift"]
linear_noise = meta37["N18 linear"]["sigma"]

D, COMMON, INPUT, REPORT = range(4)
LIMITS40 = (0.54, 0.54, 0.65, 0.26)

def obs40(d0, s0, left_minus_right, onset=0, go=250, mix=0.0, late=0.0, source=0.0, late_onset=1000, duration=0.0, deadline=450):
    """Observation only. Times are cue-relative ms. Slots retain physical left/right order."""
    signals = [torch.as_tensor(v, dtype=torch.float32) for v in (d0, s0, left_minus_right, onset, go, mix, late, source, late_onset, duration, deadline)]
    return torch.broadcast_tensors(*signals)

def delayed40(data):
    d, s, q0, q1, source, onset, dur, mix = observations(data)
    return obs40(d, s, q0, mix=mix, late=q1, source=source, late_onset=onset, duration=dur)

def features40(d, s, raw, last, token, active, seen, t, elapsed, mix):
    return step_features(d, s, raw, last, token, active, seen, t, elapsed, mix)

def mixed_projection40(ad, ac, d, s):
    return (ad * d, ac * s)

def simulate40(obs, params, noise, *, track=False, options=None, linear=False):
    """In differentiable mode output arrays at every other time step for the shared loss."""
    opt = {} if options is None else options
    d0, s0, q0, cuestart, go, mix, q1, source, onset, dur, deadline = obs
    steps = noise.shape[0]
    shape = torch.broadcast_shapes(d0.shape, (*params.shape[:-2], 1), noise.shape[1:-1])
    l = ((s0 + d0) * 0.5).expand(shape)
    r = ((s0 - d0) * 0.5).expand(shape)
    acc = d0.expand(shape)
    rates = []
    limits = []
    control = []
    active_region = []
    traces = []
    eligible = []
    event_times = []
    sign_trace = []
    scale = opt.get('noise_scale', 1.0)
    std = CIRCUIT.sigma * np.sqrt(dt / tau) * scale
    step = dt / tau
    limits_par = torch.as_tensor(LIMITS40, dtype=params.dtype)
    for i in range(steps + 1):
        t = i * 5
        active = (onset <= t) & (t < onset + dur)
        seen = onset <= t
        token = (source * seen).expand(shape)
        prior = q0 * (cuestart <= t)
        raw = (prior + q1 * active).expand(shape)
        last = torch.where(seen, q1, prior).expand(shape)
        if 'pulse' in opt and opt['pulse_at'] <= t < opt['pulse_at'] + 40 and (opt['pulse_kind'] == 'upstream'):
            raw = raw + opt['pulse']
            last = last + opt['pulse']
        if opt.get('pulse_kind') == 'state' and t == opt['pulse_at']:
            l = (l + opt['pulse'] * 0.5).clamp_min(0.0)
            r = (r - opt['pulse'] * 0.5).clamp_min(0.0)
        d = l - r
        s = l + r
        mix_now = torch.full_like(mix, opt['mix_after']) if t >= opt.get('mix_switch', 1000) else mix
        feature_map = opt.get('feature_map', features40)
        f = feature_map(d, s, raw, last, token, active.expand(shape).to(l.dtype), seen.expand(shape).to(l.dtype), t, (torch.clamp((t - onset) / 130.0, 0.0, 1.0) * seen).expand(shape), mix_now.expand(shape))
        factors = limits_par * torch.tanh(torch.einsum('...tf,...kf->...tk', f, params))
        if 'replay' in opt:
            factors = torch.broadcast_to(opt['replay'][i], factors.shape)
        if 'on' in opt:
            factors = factors * torch.as_tensor(opt['on'], dtype=l.dtype)
        ad, ac, g, thr = factors.unbind(-1)
        u = raw * torch.exp(g)
        if opt.get('pulse_kind') == 'delivered' and opt['pulse_at'] <= t < opt['pulse_at'] + 40:
            u = u + opt['pulse']
        differential, common = mixed_projection40(ad, ac, d, s)
        fl = CIRCUIT.background + CIRCUIT.self_excitation * l - CIRCUIT.inhibition * r + (u + differential + common) * 0.5
        fr = CIRCUIT.background + CIRCUIT.self_excitation * r - CIRCUIT.inhibition * l + (-u - differential + common) * 0.5
        limit = CIRCUIT.threshold + thr
        if track:
            rates.append(torch.stack((l, r), dim=-1))
            limits.append(limit)
            control.append(factors)
            active_region.append(((fl > 0) & (fr > 0)).to(l.dtype))
        if i % 2 == 0:
            strength = 0.46 + acc.abs() if linear else torch.maximum(l, r)
            traces.append(torch.stack((strength - limit, acc if linear else d), dim=-1))
            eligible.append(((t >= go) & (t <= deadline)).expand(shape))
            event_times.append(torch.broadcast_to((t - go) / (deadline - go).clamp_min(5), shape).clamp(0, 1))
        if linear:
            sign_trace.append(acc)
        if i == steps:
            break
        z = noise[i]
        l = (l + step * (torch.relu(fl) - l) + std * z[..., 0]).clamp_min(0.0)
        r = (r + step * (torch.relu(fr) - r) + std * z[..., 1]).clamp_min(0.0)
        if linear:
            acc = acc + step * linear_drift * u + linear_noise * np.sqrt(step) * scale * (z[..., 0] - z[..., 1]) / np.sqrt(2)
    if track:
        return dict(rates=torch.stack(rates), threshold=torch.stack(limits), coefs=torch.stack(control), coactive=torch.stack(active_region), go=go.expand(shape), deadline=deadline.expand(shape), linear=torch.stack(sign_trace) if linear else None)
    return (torch.stack(traces), torch.stack(eligible), torch.stack(event_times))

def reports40(rate, theta, go, deadline, *, time_shift=0, linear=None):
    axis = np.arange(len(rate)) * 5 + time_shift
    strength = rate.max(axis=-1) if linear is None else 0.46 + np.abs(linear)
    direction = rate[..., 1] > rate[..., 0] if linear is None else linear < 0
    expand = axis.reshape((-1,) + (1,) * (strength.ndim - 1))
    cross = (strength >= theta) & (expand >= go) & (expand <= deadline)
    any_report = cross.any(axis=0)
    j = cross.argmax(axis=0)
    selected = np.take_along_axis(direction, j[None], axis=0)[0]
    return (np.where(any_report, selected.astype(int), -1), np.where(any_report, axis[j] - go, deadline - go))

def model40(obs, params, noise, **kwargs):
    with torch.no_grad():
        result = simulate40(obs, torch.as_tensor(params, dtype=torch.float32), noise, track=True, **kwargs)
    return {k: v.numpy() if v is not None else None for k, v in result.items()}

def native40(out, internal=False, theta=None, rate=None):
    return reports40(out['rates'] if rate is None else rate, out['threshold'] if theta is None else theta, np.zeros_like(out['go']) if internal else out['go'], out['deadline'], linear=out['linear'])
FAMILIES40 = {'Fixed': {}, 'Static': {D: [0], COMMON: [0], INPUT: [0]}, 'Input': {INPUT: range(F)}, 'Differential': {D: range(F)}, 'Common': {COMMON: range(F)}, 'Input + differential': {INPUT: range(F), D: range(F)}, 'Input + common': {INPUT: range(F), COMMON: range(F)}, 'Dual recurrence': {D: range(F), COMMON: range(F)}, 'Coordinated': {D: range(F), COMMON: range(F), INPUT: range(F)}, 'Threshold': {REPORT: range(F)}, 'Input + threshold': {INPUT: range(F), REPORT: range(F)}, 'Differential + threshold': {D: range(F), INPUT: range(F), REPORT: range(F)}, 'Timed + context': {D: range(7), COMMON: range(7), INPUT: range(F)}}
COST40 = {'N39': (0.0, 0.0, 0.1, 0.0, 0.0), 'Balanced': (0.75, 0.25, 0.1, 0.32, 0.0), 'Omission': (0.2, 1.25, 0.1, 0.15, 0.0), 'Error': (1.7, 0.1, 0.05, 0.42, 0.0), 'Speed': (0.5, 0.3, 0.7, 0.15, 0.0), 'Retention': (0.75, 0.25, 0.1, 0.32, 0.85)}
BATCH40 = 56
STEPS40 = 160

def mask40(family):
    m = np.zeros((4, F), np.float32)
    for k, indices in FAMILIES40[family].items():
        m[k, list(indices)] = 1.0
    return m

def task_loss40(sampled, direction, cost):
    rate, eligible, elapsed = sampled
    foil_w, omit_w, delay_w, space_w, _ = cost
    choice = torch.sigmoid(rate[..., 1] * direction[None] / 0.21)
    hazard = 0.52 * torch.sigmoid(rate[..., 0] / 0.065) * eligible
    survival = torch.cumprod(1 - hazard, dim=0)
    mass = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), dim=0) * hazard
    success = (mass * choice).sum(0)
    foil = (mass * (1 - choice)).sum(0)
    omission = survival[-1]
    spatial = -torch.log(choice[35:41].mean(0).clamp_min(5e-05))
    return -success.clamp_min(5e-05).log() + foil_w * foil + omit_w * omission + delay_w * ((mass * elapsed).sum(0) + omission) + space_w * spatial

def train40(names, seeds, costlabel, *, steps=STEPS40, batch=BATCH40):
    cost = COST40[costlabel]
    init = torch.zeros((len(seeds), len(names), 4, F))
    params = torch.nn.Parameter(init)
    masks40 = torch.as_tensor(np.stack([mask40(n) for n in names]))[None]
    opt = torch.optim.Adam([params], lr=0.023)
    logs = [params.detach().numpy().copy()]
    learning = []
    for k in range(1, steps + 1):
        task = combine([trial_batch(batch, s + k * 3571, MEM_SEEDS[i]) for i, s in enumerate(seeds)])
        obs = tuple((x[:, None] for x in delayed40(task)))
        noise = torch.stack([innovations(s + k * 3877, (n_steps, batch, 2)) for s in seeds], dim=1)[:, :, None]
        y = torch.as_tensor(1 - 2 * task['target'][:, None], dtype=torch.float32)
        w = params * masks40
        scored = simulate40(obs, w, noise)
        losses = task_loss40(scored, y, cost)
        loss = losses.mean(-1) + 0.0025 * w.square().sum((-1, -2))
        if cost[-1] > 0:
            fam = torch.as_tensor(task['scene'] == 0)
            ref = names.index('Fixed')
            err = (scored[0][35:47, ..., 1] - scored[0][35:47, :, ref:ref + 1, :, 1]).square().mean(0)
            loss = loss + cost[-1] * (err * fam[:, None]).sum(-1) / fam[:, None].sum(-1).clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_value_(params, 2.0)
        opt.step()
        logs.append((params * masks40).detach().numpy().copy())
        if k % 20 == 0:
            learning.extend(((costlabel, s, name, k, float(loss[i, j].detach())) for i, s in enumerate(seeds) for j, name in enumerate(names)))
    return (np.stack(logs), learning)

def groups40(task):
    return {'All': np.ones(len(task['target']), bool), **regime_masks(task), **{name: task['scene'] == i for i, name in enumerate(SCENES)}}

def measures40(out, target, ix):
    rates = out['rates']
    d = rates[..., 0] - rates[..., 1] if out['linear'] is None else out['linear']
    signs = 1 - 2 * target
    decision, rt = native40(out)
    internal, irt = native40(out, True)
    correct = decision == target
    answer = decision >= 0
    a = answer[ix].mean()
    c = correct[ix].mean()
    e = (answer & ~correct)[ix].mean()
    mean = lambda v: float(np.asarray(v)[ix].mean())
    median = lambda v, m: float(np.median(v[m])) if m.any() else np.nan
    return dict(Correct=c, Foil=e, Omit=1 - a, Response=a, Conditional=c / a if a else np.nan, Internal=(internal[ix] == target[ix]).mean(), Spatial=mean(d[20:36].mean(0) * signs), Late=mean(d[70] * signs), State=(d[70, ix] * signs[ix] > 0).mean(), Total=mean(rates[46:53].sum(-1).mean(0)), RT=median(rt, ix & answer), Censored=median(rt, ix), CorrectRT=median(rt, ix & correct), FoilRT=median(rt, ix & answer & ~correct), InternalRT=median(irt, ix), Coactive=float(out['coactive'][:, ix].mean()))

def test40(i, setting='held', n=960, seed=None):
    seed = 40920 + i if seed is None else seed
    memory = MEM_SEEDS[(i + 2) % len(MEM_SEEDS)] if setting == 'checkpoint' else MEM_SEEDS[i]
    name = setting if setting in ('pairs', 'state', 'late', 'distractor') else 'train'
    task = trial_batch(n, seed, memory, name)
    if setting == 'weak reliable':
        pick = task['source'] > 0
        task['q1'][pick] *= 0.55
    return (task, innovations(seed + 847, (n_steps, n, 2)))


def factorial_batch(paired_seeds):
    seeds, eval_seeds = paired_seeds
    fits,_ = train40(("Coordinated",),tuple(seeds),"Balanced")
    factorial = np.empty((len(seeds),2,2,2,2))
    for i,evaluation_seed in enumerate(eval_seeds):
        task, noise = test40(i,seed=int(evaluation_seed))
        obs = delayed40(task)
        keep = groups40(task)["Corrective"]
        for d,c,g in product((0,1),repeat=3):
            out = model40(obs,fits[-1,i,0],noise,options={"on":(d,c,g,0)})
            measurement = measures40(out,task["target"],keep)
            factorial[i,d,c,g] = [measurement["State"],measurement["Response"]]
    return factorial


def factorial_results(replicates=20, workers=5):
    design = pd.read_csv(Path(__file__).resolve().parents[1]/"data"/"factorial_design.csv")
    pairs = list(zip(design.Seed.to_numpy().reshape(-1,5),design.Evaluation.to_numpy().reshape(-1,5)))[:replicates]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_memories,initargs=(donor_memories(),)) as pool:
        factorial = np.concatenate(list(pool.map(factorial_batch,pairs)))
    effects = 100*np.stack((factorial[:,1].mean((1,2))-factorial[:,0].mean((1,2)),
                            factorial[:,:,1].mean((1,2))-factorial[:,:,0].mean((1,2))))
    rows = []
    for k,modulation in enumerate(("Differential","Common")):
        for j,outcome in enumerate(("Target-favoring state at 350 ms","Any report")):
            for (seed,donor),effect in zip(design[["Seed","Donor"]].itertuples(index=False,name=None),effects[k,:,j]):
                rows.append((seed,donor,modulation,outcome,effect))
    return pd.DataFrame(rows,columns=["Seed","Donor","Modulation","Outcome","Effect (pp)"])

