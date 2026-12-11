from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import torch

from . import dynamics
from .association import donor_memories, initialize_memories, frozen_memories

syn = vars(dynamics)
cir = dynamics.CIRCUIT
clock = dynamics.Clock(end_ms=450)
dt, tau, h = clock.step_ms, clock.tau_ms, clock.ratio
n_steps = clock.end_ms // dt
kd = cir.self_excitation + cir.inhibition - 1
ks = cir.self_excitation - cir.inhibition - 1
sref = 2 * cir.initial_rate
meta37 = {"N18 linear": {"drift": .6625, "sigma": .1743}}

feature_names = ('offset', 'clock', 'pulse', 'since cue', 'channel', 'channel × pulse', 'scene novelty', 'state magnitude', 'state–cue agreement', 'channel × agreement', 'cue magnitude')
F = len(feature_names)
S = [0]
T = [0, 1, 2, 3]
C = [*T, 4, 5, 6]
ALL = list(range(F))
binding = {'Fixed': ([], []), 'Input only': ([], S), 'Static recurrence': (S, []), 'Joint static': (S, S), 'Temporal recurrence': (T, []), 'Context recurrence': (C, []), 'State recurrence': (ALL, []), 'Adaptive input': ([], ALL), 'Joint adaptive': (ALL, ALL), 'Protected joint': (ALL, ALL), 'Linear': ([], S), 'Joint context': (C, ALL), 'Joint common': (ALL, ALL)}

def mask(which):
    m = np.zeros((2, F), np.float32)
    for channel, fields in enumerate(binding[which]):
        m[channel, fields] = 1
    return m
BASE = np.zeros((2, F), np.float32)
CORE_SEEDS = (39011, 39012, 39013, 39014, 39015)
MEM_SEEDS = (6111, 6112, 6113, 6114, 6115)
GO = 250
SCENES = ('Familiar', 'Novel', 'Mixed novel cue', 'Mixed familiar cue')
pairs_by_scene = [[(i, j) for i in range(5) for j in range(i + 1, 5)], [(i, j) for i in range(5, 8) for j in range(i + 1, 8)], [(i, j) for i in range(5) for j in range(5, 8)]]
reserved = {(0, 4), (1, 3), (5, 7), (0, 6), (1, 7), (2, 5), (3, 6), (4, 7)}

def trial_batch(n, seed, memory=6111, setting='train', *, forced_scene=None):
    rng = np.random.default_rng(seed)
    mode = rng.choice(4, n, p=[0.22, 0.37, 0.23, 0.18]) if forced_scene is None else np.full(n, forced_scene)
    scenes = np.empty((n, 2), np.int64)
    for j in range(3):
        sel = np.minimum(mode, 2) == j
        pool = [p for p in pairs_by_scene[j] if (p in reserved) == (setting == 'pairs')]
        scenes[sel] = np.array(pool)[rng.integers(len(pool), size=sel.sum())]
    flip = rng.random(n) < 0.5
    scenes[flip] = scenes[flip, ::-1]
    target = rng.integers(0, 2, n)
    target[mode == 2] = (scenes[mode == 2, 1] >= 5).astype(int)
    target[mode == 3] = (scenes[mode == 3, 1] < 5).astype(int)
    high = rng.random(n) < 0.55
    early_weight = np.where(mode == 0, 0.90, 0.70)
    p_late = np.where(high, 0.90, 0.50)
    if setting == 'distractor':
        p_late = np.where(high, 0.85, 0.42)
    witness1 = np.where(rng.random(n) < early_weight, target, 1 - target)
    witness2 = np.where(rng.random(n) < p_late, target, 1 - target)
    row = np.arange(n)
    identities = np.column_stack((scenes[row, witness1], scenes[row, witness2]))
    mapping = frozen_memories()[memory]
    cue = np.asarray(mapping['cue_for_object'])[identities]
    weight = np.asarray(mapping['cue_to_identity'])
    slot_scores = weight[cue[:, :, None], scenes[:, None, :]]
    cue_diff = (slot_scores[..., 0] - slot_scores[..., 1]) / 5.7
    q0 = cue_diff[:, 0] * rng.uniform(0.048, 0.118, n)
    size = rng.uniform(0.23, 0.47, n)
    size = np.where(mode == 0, size * 0.72, size)
    if setting == 'distractor':
        size = np.where(high, size, size * 1.42)
    q1 = cue_diff[:, 1] * size
    magnitude = rng.uniform(0.015, 0.46, n)
    if setting == 'state':
        magnitude = rng.uniform(0.3, 0.68, n)
    sign = np.sign(q0) * np.where(rng.random(n) < 0.17, -1, 1)
    d0 = sign * magnitude
    total = rng.uniform(0.8, 1.02, n)
    total = np.maximum(total, abs(d0) + 0.04)
    later_choices = [120, 150, 180, 200] if setting != 'late' else [215, 245, 275, 300]
    onset = rng.choice(later_choices, n)
    duration = rng.choice([65, 85, 105], n) if setting != 'late' else rng.choice([35, 115, 135], n)
    locations = np.stack((rng.uniform(0.1, 0.38, n), rng.uniform(0.62, 0.9, n)), axis=-1)
    return {k: np.asarray(v) for k, v in dict(scene=mode, items=scenes, location=locations, target=target, cue=cue, early_witness=witness1, late_witness=witness2, d0=d0, s0=total, q0=q0, q1=q1, source=np.where(high, 1.0, -1.0), onset=onset, duration=duration, memory=np.full(n, memory)).items()}

def combine(rows):
    return {k: np.stack([d[k] for d in rows]) for k in rows[0]}

def observations(data):
    return tuple((torch.as_tensor(np.asarray(data[k]), dtype=torch.float32) for k in ('d0', 's0', 'q0', 'q1', 'source', 'onset', 'duration'))) + (torch.as_tensor((data['items'] >= 5).mean(-1), dtype=torch.float32),)

def innovations(seed, shape):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32))

def step_features(d, s, raw, last, signal, active, seen, t, elapsed, mix):
    align = (d / 0.5).clamp(-2.0, 2.0) * torch.tanh(last / 0.12)
    return torch.stack((torch.ones_like(d), torch.full_like(d, (t - 180.0) / 180.0), active, elapsed, signal, signal * active, mix, (d / 0.5).abs().clamp(max=2.0), align, signal * align, (raw / 0.5).abs().clamp(max=2.0)), dim=-1)
ALPHA_LIMIT = 0.54
LOG_GAIN_LIMIT = 0.65

def rollout(obs, weights, masks_, noise, *, is_linear=None, common_mask=None, record=False, options=None):
    d0, s0, q0, q1, source, onset, dur, mix = obs
    shape = (*weights.shape[:-2], d0.shape[-1])
    alpha_w, gain_w = (weights * masks_).unbind(-2)
    l = (s0 + d0).expand(shape) / 2
    r = (s0 - d0).expand(shape) / 2
    accumulator = d0.expand(shape)
    options = options or {}
    r_hist = []
    a_hist = []
    g_hist = []
    u_hist = []
    accum_hist = []
    score_hist = []
    check_ticks = tuple(range(GO // dt, n_steps + 1, 2))
    std = cir.sigma * np.sqrt(h) * options.get('noise_scale', 1.0)
    diagonal = 0.55
    for i, t in enumerate(clock.times):
        t = int(t)
        active = ((onset <= t) & (t < onset + dur)).expand(shape).to(l.dtype)
        seen = (onset <= t).expand(shape).to(l.dtype)
        token = (source * seen).expand(shape)
        elapsed = (torch.clamp((t - onset) / 130.0, 0.0, 1.0) * seen).expand(shape)
        prior = q0.expand(shape)
        late = q1.expand(shape)
        if options.get('state_at', -1) == t:
            j = options['state_delta']
            l = torch.clamp_min(l + j * 0.5, 0.0)
            r = torch.clamp_min(r - j * 0.5, 0.0)
            accumulator = accumulator + j
        pulse = options.get('pulse')
        early_pulse = pulse is not None and options['pulse_at'] <= t < options['pulse_at'] + options['pulse_duration']
        raw = prior + late * active
        evidence = torch.where(seen.bool(), late, prior)
        if early_pulse and options['pulse_place'] == 'upstream':
            raw = raw + pulse
            evidence = evidence + pulse
        visible_mix = mix.expand(shape)
        if options.get('context_at', 10000) <= t:
            visible_mix = torch.full_like(visible_mix, options['context_value'])
        phi = step_features(l - r, l + r, raw, evidence, token, active, seen, t, elapsed, visible_mix)
        a = ALPHA_LIMIT * torch.tanh((phi * alpha_w[..., None, :]).sum(-1))
        g = LOG_GAIN_LIMIT * torch.tanh((phi * gain_w[..., None, :]).sum(-1))
        if options.get('rec_off'):
            a = torch.zeros_like(a)
        if options.get('input_off'):
            g = torch.zeros_like(g)
        if 'rec_replay' in options:
            a = options['rec_replay'][i].expand(shape)
        if 'gain_replay' in options:
            g = options['gain_replay'][i].expand(shape)
        current = raw * torch.exp(g)
        add_current = 0.0
        a_weight = a
        if options.get('equivalent_current'):
            add_current = a * (l - r)
            a_weight = 0.0
        if early_pulse and options['pulse_place'] == 'delivered':
            current = current + pulse
        d = l - r
        s = l + r
        differential = a_weight * d + add_current
        common = 0.0
        if common_mask is not None:
            common = torch.where(common_mask[..., None], a * s, torch.zeros_like(s))
            differential = torch.where(common_mask[..., None], torch.zeros_like(differential), differential)
        if options.get('alternate_mode') == 'common':
            differential = add_current
            common = a * s
        if options.get('alternate_mode') == 'rotated':
            lr_sign = options['rotation_sign']
            differential = a * (d + lr_sign * s) / 2 + add_current
            common = a * (s + lr_sign * d) / 2
        if record:
            r_hist.append(torch.stack((l, r), dim=-1))
            a_hist.append(a)
            g_hist.append(g)
            u_hist.append(current)
            accum_hist.append(accumulator)
        if i in check_ticks:
            score = torch.stack((l, r), dim=-1)
            if is_linear is not None:
                lin = torch.stack((0.46 + accumulator, 0.46 - accumulator), dim=-1)
                score = torch.where(is_linear[..., None, None], lin, score)
            score_hist.append(score)
        if i == n_steps:
            break
        innov = noise[i]
        drive_l = cir.background + diagonal * l - 0.8 * r + (current + differential + common) * 0.5
        drive_r = cir.background + diagonal * r - 0.8 * l + (-current - differential + common) * 0.5
        l = torch.clamp_min(l + h * (torch.relu(drive_l) - l) + std * innov[..., 0], 0.0)
        r = torch.clamp_min(r + h * (torch.relu(drive_r) - r) + std * innov[..., 1], 0.0)
        if is_linear is not None or record:
            accumulator = accumulator + h * meta37['N18 linear']['drift'] * current + meta37['N18 linear']['sigma'] * np.sqrt(h) * options.get('noise_scale', 1.0) / np.sqrt(2) * (innov[..., 0] - innov[..., 1])
    if record:
        return tuple((torch.stack(x) for x in (r_hist, a_hist, g_hist, u_hist, accum_hist)))
    return (torch.stack(score_hist), phi[..., 0], check_ticks)

def inference(data, w, which, noise, **options):
    m = torch.as_tensor(mask(which))[None]
    o = tuple((v[None] for v in observations(data)))
    common = torch.ones(1, dtype=torch.bool) if which == 'Joint common' else None
    with torch.no_grad():
        out = rollout(o, torch.as_tensor(w, dtype=torch.float32)[None], m, noise[:, None], common_mask=common, record=True, options=options)
    return tuple((v[:, 0].numpy() for v in out))

def native(trace, acc, model):
    use_linear = model == 'Linear'
    return [syn['control_decision'](acc, clock=clock, go=go) if use_linear else syn['pool_decision'](trace, clock=clock, go=go) for go in (0, GO)]
learning_rate = 0.025
speed_default = 0.1
BATCH = 64

def objective(score, direction, times, speed):
    strength = score.amax(-1)
    difference = (score[..., 0] - score[..., 1]) * direction[None]
    hazard = 0.52 * torch.sigmoid((strength - cir.threshold) / 0.065)
    survival = torch.cumprod(1 - hazard, dim=0)
    start = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), dim=0)
    mass = start * hazard
    correct = (mass * torch.sigmoid(difference / 0.21)).sum(0)
    t = torch.as_tensor(np.asarray(times), dtype=score.dtype).reshape(-1, 1, 1, 1)
    elapsed = (mass * t).sum(0) + survival[-1]
    return -torch.log(correct.clamp_min(5e-05)) + speed * elapsed

def train(which, seed_values, mem_values, checkpoints, speed, *, label):
    m = torch.as_tensor(np.stack([mask(v) for v in which]))[None]
    params = torch.nn.Parameter(torch.zeros((len(seed_values), len(which), 2, F)))
    opt = torch.optim.Adam([params], lr=learning_rate)
    islinear = torch.as_tensor([v == 'Linear' for v in which])[None] if 'Linear' in which else None
    iscommon = torch.as_tensor([v == 'Joint common' for v in which])[None] if 'Joint common' in which else None
    weights = {0: params.detach().numpy().copy()}
    loss_rows = []
    start = perf_counter()
    for step in range(1, max(checkpoints) + 1):
        data = combine([trial_batch(BATCH, seed + step * 3571, mem) for seed, mem in zip(seed_values, mem_values, strict=True)])
        obs = tuple((v[:, None] for v in observations(data)))
        noise = torch.stack([innovations(seed + step * 3877, (n_steps, BATCH, 2)) for seed in seed_values], dim=1)[:, :, None]
        direction = torch.as_tensor((1 - 2 * data['target'])[:, None], dtype=torch.float32)
        score, _, ticks = rollout(obs, params, m, noise, is_linear=islinear, common_mask=iscommon)
        cost = objective(score, direction, (np.array(ticks) * dt - GO) / (clock.end_ms - GO), speed).mean(-1)
        loss = cost + 0.0025 * (params * m).square().sum((-1, -2))
        if 'Protected joint' in which:
            old_mask = torch.as_tensor(data['scene'] == 0)
            chosen = which.index('Protected joint')
            dif = (score[:, :, chosen] - score[:, :, which.index('Fixed')].detach()).square().mean(dim=(0, -1))
            protect = 2.0 * (dif * old_mask).sum(-1) / old_mask.sum(-1).clamp_min(1)
            penalty = torch.zeros_like(loss)
            penalty[:, chosen] = protect
            loss = loss + penalty
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_value_(params, 2.0)
        opt.step()
        if step in checkpoints:
            weights[step] = params.detach().numpy().copy()
            for j, ss in enumerate(seed_values):
                for k, name in enumerate(which):
                    loss_rows.append((label, ss, name, step, BATCH * step, float(cost[j, k].detach())))
    return (weights, loss_rows)
seeds_eval = [39100 + v for v in range(len(CORE_SEEDS))]
eval_spec = {name: n for name, n in (('held', 1200), ('pairs', 960), ('state', 960), ('late', 960), ('distractor', 960), ('more noise', 960), ('cross-checkpoint', 960))}

def held_set(idx, setting):
    dataset = trial_batch(eval_spec[setting], seeds_eval[idx] + 711 * list(eval_spec).index(setting), MEM_SEEDS[(idx + 3) % len(CORE_SEEDS)] if setting == 'cross-checkpoint' else MEM_SEEDS[idx], setting if setting not in ('held', 'more noise', 'cross-checkpoint') else 'train')
    noise = innovations(seeds_eval[idx] + 2477 * list(eval_spec).index(setting), (n_steps, len(dataset['scene']), 2))
    return (dataset, noise)

def regime_masks(d):
    tar = d['target']
    return {'Corrective': (d['source'] > 0) & (d['late_witness'] == tar) & ((1 - 2 * tar) * d['d0'] < 0), 'Supporting': (d['source'] > 0) & (d['late_witness'] == tar) & ((1 - 2 * tar) * d['d0'] > 0), 'Distractor': (d['source'] < 0) & (d['late_witness'] != tar) & ((1 - 2 * tar) * d['d0'] > 0)}


def behavior(reports, target, include):
    side, rt = reports
    reported = (side >= 0) & include
    correct = (side == target) & include
    return {'N': int(include.sum()), 'Correct': correct.sum() / include.sum(), 'Report': reported.sum() / include.sum(), 'Conditional': correct.sum() / reported.sum() if reported.any() else np.nan, 'Censored RT': float(np.median(rt[include]))}

def cue_aligned39(seed, task, rates, groups, time, dt):
    target_sign = 1 - 2 * task['target']
    trial_index = np.arange(len(target_sign))
    at_onset = task['onset'] // dt
    time_index = (time[:, None] + task['onset'][None, :]) // dt
    contrasts = {m: (v[..., 0] - v[..., 1]) * target_sign for m, v in rates.items()}
    for group in REPORT_REGIMES:
        side_sign = -1 if group == 'Corrective' else 1
        matched = groups[group] & np.logical_and.reduce([path[at_onset, trial_index] * side_sign > 0 for path in contrasts.values()])
        for model, contrast in contrasts.items():
            values = contrast[time_index, trial_index[None, :]]
            for selection, keep in (('Matched cue-onset bias', matched), ('All group trials', groups[group])):
                for ts, val in zip(time, values[:, keep].mean(1), strict=True):
                    yield (seed, model, group, selection, ts, val, int(keep.sum()))

def fixed_donor_summary(table, value):
    groups = table.groupby('Donor')[value].agg(['mean', 'var', 'count'])
    weights = groups['count'] / groups['count'].sum()
    components = weights ** 2 * groups['var'] / groups['count']
    mean = float(weights @ groups['mean'])
    variance = components.sum()
    df = variance ** 2 / (components ** 2 / (groups['count'] - 1)).sum() if variance else np.inf
    halfwidth = student_t.ppf(0.975, df) * np.sqrt(variance)
    return {'Mean': mean, 'Low': mean - halfwidth, 'High': mean + halfwidth}


BASE_MODELS = ("Fixed", "Joint static", "Joint adaptive", "Joint common")
PERFORMANCE_MODELS = BASE_MODELS[:3]
REPORT_REGIMES = ("Corrective", "Distractor")
ALIGN_COLUMNS = ["Seed","Model","Group","Selection","Cue-relative time","Contrast","N"]


def performance_batch(replicate):
    if replicate == 0:
        seeds, evaluations = CORE_SEEDS, seeds_eval
        models = BASE_MODELS
    else:
        j = 5*(replicate-1)
        seeds = range(90_001+j,90_006+j)
        evaluations = range(9_390_101+j,9_390_106+j)
        models = PERFORMANCE_MODELS
    fits, _ = train(models,seeds,MEM_SEEDS,(200,),speed_default,label="Two-cue training")
    summaries, aligned, common_control = [], [], []
    for i,(seed,evaluation,donor) in enumerate(zip(seeds,evaluations,MEM_SEEDS)):
        task = trial_batch(1200,evaluation,donor)
        noise = innovations(evaluation,(n_steps,1200,2))
        groups = regime_masks(task)
        target = task["target"]
        paths = {}
        for j,model in enumerate(models):
            rates,*_,acc = inference(task,fits[200][i,j],model,noise)
            if model in PERFORMANCE_MODELS:
                paths[model] = rates
                _,report = native(rates,acc,model)
                for group in REPORT_REGIMES:
                    summaries.append(dict(Seed=seed,Donor=donor,Model=model,Group=group,
                                          **behavior((report.side,report.rt),target,groups[group])))
            elif model == "Joint common":
                off = inference(task,fits[200][i,j],model,noise,rec_off=True)[0]
                for name,path in (("Common off",off),("Learned",rates)):
                    report = syn["pool_decision"](path,clock=clock,go=GO)
                    common_control.append(dict(Seed=seed, **{"Spatial path":name},
                        **behavior((report.side,report.rt),target,groups["Corrective"])))
        compared = {model:paths[model] for model in PERFORMANCE_MODELS[1:]}
        aligned.extend(cue_aligned39(seed,task,compared,groups,np.arange(-100,221,dt),dt))
    return summaries, aligned, common_control


def two_cue_results(replicates=20, workers=5):
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_memories,initargs=(donor_memories(),)) as pool:
        batches = list(pool.map(performance_batch,range(replicates)))
    performance = pd.DataFrame([row for batch in batches for row in batch[0]])
    aligned = pd.DataFrame([row for batch in batches for row in batch[1]],columns=ALIGN_COLUMNS)
    intervals = pd.DataFrame([dict(Group=g,Model=m,**fixed_donor_summary(q,"Correct"))
                             for (g,m),q in performance.groupby(["Group","Model"])])
    common = pd.DataFrame(batches[0][2])
    return performance, aligned.loc[aligned.Selection.eq("Matched cue-onset bias")], intervals, common

