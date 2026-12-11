from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
import torch

from .association import donor_memories, initialize_memories, frozen_memories
from .regulation import F, MEM_SEEDS, innovations
from .channels import D, COMMON, INPUT, REPORT, LIMITS40, obs40, model40, reports40, task_loss40, simulate40


SZ41 = 11
EVAL_SEEDS = (41111, 41112, 41113, 41114, 41115)
FEEDBACK41 = 512
BATCH41 = 16
L41 = FEEDBACK41 // BATCH41
COST41 = (0.75, 0.25, 0.1, 0.32, 0.0)
BASE41 = np.zeros((4, F), np.float32)

def scenes41(n, seed, seed_index, phase, group='Novel', *, transfer=False):
    rng = np.random.default_rng(seed)
    perm = MEM_SEEDS[seed_index] % 2
    new = np.arange(5 + 3 * ((phase + perm) % 2), 8 + 3 * ((phase + perm) % 2))
    old = np.arange(5)
    other = np.arange(5 + 3 * ((1 - phase + perm) % 2), 8 + 3 * ((1 - phase + perm) % 2))
    pools = {'Novel': (new, new), 'Familiar': (old, old), 'Mixed novel': (new, old), 'Mixed familiar': (old, new), 'Previous novel': (other, other)}
    tar, alts = pools[group]
    wanted = np.concatenate([rng.permutation(tar) for _ in range((n + len(tar) - 1) // len(tar))])[:n]
    foil = np.asarray([rng.choice(alts[alts != x]) for x in wanted])
    side = rng.integers(0, 2, n)
    slots = np.where(side[:, None] == np.arange(2), wanted[:, None], foil[:, None])
    location = np.column_stack((rng.uniform(0.08, 0.42, n), rng.uniform(0.58, 0.92, n)))
    sign = rng.choice(np.array([-1.0, 1.0]), n)
    prep = sign * rng.uniform(0.03, 0.4 if not transfer else 0.63, n)
    total = rng.uniform(0.84, 1.02, n)
    timing = rng.choice([0, 10, 20, 30] if transfer else [0], n)
    clarity = rng.uniform(0.068, 0.108, n) if not transfer else rng.uniform(0.035, 0.1, n)
    return dict(items=slots, cue=wanted, x=location, target=side, d0=prep, s0=total, mix=(slots >= 5).mean(-1), onset=timing, gain=clarity, go=timing + 250, deadline=timing + 465)

def memory41(i):
    W = np.zeros((SZ41, SZ41), np.float32)
    rec = frozen_memories()[MEM_SEEDS[i]]
    W[:5, :5] = rec['cue_to_identity'][rec['cue_for_object'][:5], :5]
    return W

def subset41(task, idx):
    return {k: v[idx] for k, v in task.items()}

def memory_steps41(initial, task):
    weights = torch.nn.Parameter(torch.as_tensor(initial).clone())
    opt = torch.optim.Adam([weights], lr=0.05)
    cue = torch.as_tensor(task['cue'])
    items = torch.as_tensor(task['items'])
    label = torch.as_tensor(task['target'])
    trajectory = [weights.detach().numpy().copy()]
    for i in range(len(cue)):
        p = weights[cue[i], items[i]][None]
        loss = torch.nn.functional.cross_entropy(p, label[i:i + 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trajectory.append(weights.detach().numpy().copy())
    return np.stack(trajectory)

def input41(task, memory):
    score = np.asarray(memory)[task['cue'][:, None], task['items']]
    q = (score[..., 0] - score[..., 1]) * task['gain']
    o = obs40(task['d0'], task['s0'], q, onset=task['onset'], go=task['go'], mix=task['mix'], deadline=task['deadline'])
    return (o, score)

def mask41(*rows):
    m = np.zeros((4, F), np.float32)
    m[list(rows)] = 1.0
    m[:, [2, 3, 4, 5, 9]] = 0.0
    return m
warm_mask41 = mask41(D, COMMON, INPUT)

def fit_policies41(task, memory, initial, trainable, seed, kind):
    base = torch.as_tensor(initial, dtype=torch.float32)
    params = torch.nn.Parameter(torch.zeros_like(base))
    mask = torch.as_tensor(trainable, dtype=torch.float32)
    adam = torch.optim.Adam([params], lr=0.034)
    history = [initial.copy()]
    losses = []
    for k in range(L41):
        start = k * BATCH41
        ix = slice(start, start + BATCH41)
        batch = subset41(task, ix)
        choice = batch['target']
        n = len(choice)
        observations = []
        for j, tag in enumerate(kind):
            m = memory[start] if tag == 'learning' else memory[64] if tag == 'partial' else memory[0]
            observations.append(input41(batch, m)[0])
        obs = tuple((torch.stack(v) for v in zip(*observations, strict=True)))
        noise = innovations(seed + 3449 * k, (100, 1, n, 2))
        score = simulate40(obs, base + params * mask, noise)
        y = torch.as_tensor(1 - 2 * choice, dtype=torch.float32)[None]
        cost = task_loss40(score, y, COST41).mean(-1)
        loss = cost + 0.0025 * (params * mask).square().sum((-1, -2))
        adam.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_value_(params, 2.0)
        adam.step()
        history.append((base + params * mask).detach().numpy().copy())
        losses.append(loss.detach().numpy())
    return (np.stack(history), np.stack(losses))

def protocol41(i, phase, history='Standard'):
    s = EVAL_SEEDS[i] + 7733 * phase
    first = scenes41(FEEDBACK41, s, i, phase, transfer=history == 'Adverse prep')
    held = {g: scenes41(300, s + 764 + k * 79, i, phase, g) for k, g in enumerate(('Novel', 'Familiar', 'Mixed novel', 'Mixed familiar', 'Previous novel'))}
    return (first, held)


def crossing42(x, y, level):
    hit = np.flatnonzero(np.isfinite(y) & (y >= level))
    if not len(hit):
        return np.nan
    j = hit[0]
    if j == 0:
        return float(x[0])
    a, b = y[j - 1:j + 1]
    if not np.isfinite(a):
        return np.nan
    return float(x[j - 1] + (x[j] - x[j - 1]) * (level - a) / (b - a))

def eval42(task, mem, params, eps, *, linear=False, **kwargs):
    weights = np.asarray(mem)
    cues = task['cue']
    obj = task['items']
    raw = weights[..., cues[:, None], obj]
    q = (raw[..., 0] - raw[..., 1]) * task['gain']
    ob = obs40(task['d0'], task['s0'], q, onset=task['onset'], go=task['go'], mix=task['mix'], deadline=task['deadline'])
    out = model40(ob, params, eps, linear=linear, **kwargs)
    gap = (raw[..., 0] - raw[..., 1]) * (1 - 2 * task['target'])
    return (out, gap)

def times42(frame, groups, metrics, envelope='Initial familiar'):
    result = []
    normalized = []
    for key, q in frame.groupby(groups, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        nv = q[q.Group.eq('Novel')].sort_values('Age')
        fm = q[q.Group.eq('Familiar')].sort_values('Age')
        for metric in metrics:
            z = nv[metric].to_numpy(float)
            reference = fm[metric].iloc[0 if envelope == 'Initial familiar' else -1]
            denom = reference - z[0]
            floor = 5.0 if metric in ('Censored', 'RT', 'Internal', 'DiffTime') else 0.018
            valid = bool(np.isfinite(denom) and abs(denom) >= floor and np.isfinite(z).all())
            p = (z - z[0]) / denom if valid else np.full(len(z), np.nan)
            t = crossing42(nv.Age.to_numpy(), p, 0.5) if valid else np.nan
            area = np.trapz(z, nv.Age) / float(nv.Age.max())
            for age, v, x in zip(nv.Age, z, p, strict=True):
                normalized.append((*key, envelope, metric, age, v, x))
            result.append((*key, envelope, metric, valid, t, area))
    return (pd.DataFrame(result, columns=[*groups, 'Reference', 'Metric', 'Usable', 't50', 'Absolute AUC']), pd.DataFrame(normalized, columns=[*groups, 'Reference', 'Metric', 'Age', 'Absolute', 'Fraction closed']))


DEVELOPMENT_AGES = np.array([0, 16, 40, 96, 192, 384, 512])
SWEEP_AGES = np.array([0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128, 160, 192, 208, 224, 256, 320, 384, 448, 512])
BIAS43 = np.linspace(-0.6, 0.6, 9)
TOTAL43 = 0.93
HORIZON43 = 112
NDEV43 = 300
DEV_SEED43 = 430701

def trace43(task, memory, policies, noise, *, biases=None, total=None):
    """Broadcast the archived simulator over policy, checkpoint, bias and trial."""
    m = np.asarray(memory)
    raw = m[:, task['cue'][:, None], task['items']]
    sign = 1 - 2 * task['target']
    drive = (raw[..., 0] - raw[..., 1]) * task['gain']
    margin = (raw[..., 0] - raw[..., 1]) * sign
    prep = task['d0'][None, :] if biases is None else np.asarray(biases)[:, None] * sign
    rates0 = task['s0'] if total is None else np.full(len(sign), total)
    obs = obs40(prep[None, None], rates0, drive[None, :, None], onset=task['onset'], go=task['go'], mix=task['mix'], deadline=task['deadline'])
    noise = noise[:, None, None, None]
    out = model40(obs, np.asarray(policies)[:, None, None], noise)
    return (out, margin)

def reports43(out, go=None, width=None, offset=0.0):
    start = out['go'] if go is None else np.broadcast_to(go, out['go'].shape)
    stop = out['deadline'] if width is None else start + width
    return reports40(out['rates'], out['threshold'] + offset, start, stop)

def statistics43(out, target, go=None, width=None, offset=0.0):
    choice, rt = reports43(out, go, width, offset)
    answered = choice >= 0
    correct = choice == target
    sign = 1 - 2 * target
    d200 = (out['rates'][40, ..., 0] - out['rates'][40, ..., 1]) * sign
    p = answered.mean(-1)
    c = correct.mean(-1)
    return {'State': (d200 > 0).mean(-1), 'Response': p, 'Correct': c, 'Foil': p - c, 'Omit': 1 - p, 'Conditional': np.divide(c, p, out=np.full_like(c, np.nan), where=p > 0), 'RT': np.ma.median(np.ma.masked_where(~answered, rt), axis=-1).filled(np.nan), 'Censored': np.median(rt, axis=-1)}

def static_params43(constants):
    constants = np.asarray(constants, dtype=np.float32)
    m = np.zeros((len(constants), *BASE41.shape), np.float32)
    m[:, :, 0] = np.arctanh(constants / np.asarray(LIMITS40, dtype=np.float32))
    return m

def best43(frame):
    return frame.groupby(knobs43, as_index=False)[['Correct', 'Response']].mean().sort_values(['Correct', 'Response', *knobs43], ascending=[False, True, True, True, True, True]).iloc[0]


knobs43 = ["a_D", "a_C", "log gain", "threshold offset"]

def measure_windows(output, target, windows):
    rates = output['rates']
    peak = rates.max(-1) - output['threshold']
    which = rates.argmax(-1)
    spatial = ((rates[20:36, ..., 0] - rates[20:36, ..., 1]).mean(0) * (1 - 2 * target)).mean(-1)
    for go, deadline in windows:
        first, last = (go // 5, deadline // 5 + 1)
        eligible = peak[first:last] >= THRESHOLD_OFFSET
        response = eligible.any(0)
        tick = eligible.argmax(0)
        side = np.take_along_axis(which[first:last], tick[None], axis=0)[0]
        rate = response.mean(-1)
        correct = ((side == target) & response).mean(-1)
        rt = np.where(response, 5 * tick, deadline - go)
        yield (go, deadline, dict(Spatial=spatial, Censored=np.median(rt, axis=-1), Correct=correct, Conditional=np.divide(correct, rate, out=np.full_like(rate, np.nan), where=rate > 0), Omit=1 - rate, Response=rate, Foil=rate - correct))


REPORT_WINDOWS = ((150,250),(250,450))
THRESHOLD_OFFSET = -.10
READOUTS = ("Conditional","Censored","Spatial")


@lru_cache(maxsize=5)
def first_introduction(donor):
    seed = EVAL_SEEDS[donor]
    training, held = protocol41(donor,0)
    memory = memory_steps41(memory41(donor),training)
    policies,_ = fit_policies41(training,memory,BASE41[None],warm_mask41[None],seed,("learning",))
    return held,memory,policies[:,0]


@lru_cache(maxsize=5)
def second_introduction(donor):
    _, memory, regulators = first_introduction(donor)
    training, held = protocol41(donor,1)
    task = held["Novel"]
    learned = memory_steps41(memory[-1],training)
    noise = innovations(EVAL_SEEDS[donor]+7750,(HORIZON43,len(task["target"]),2))
    return task, learned, noise, np.stack((BASE41,regulators[-1]))


def opportunity_curves():
    ages = np.r_[np.arange(65),np.arange(68,513,4)]
    rows = []
    for i,seed in enumerate(EVAL_SEEDS):
        held,memory,weights = first_introduction(i)
        for group_id,(group,checkpoints) in enumerate((("Novel",ages),("Familiar",np.array([0,512])))):
            task = held[group]
            noise = innovations(seed+1116+group_id,(HORIZON43,1,len(task["target"]),2))
            for chunk in np.array_split(checkpoints,(len(checkpoints)+11)//12):
                output,_ = eval42(task,memory[chunk],weights[chunk//BATCH41],noise)
                for go,deadline,stats in measure_windows(output,task["target"],REPORT_WINDOWS):
                    rows.extend(dict(Seed=seed,Model="Memory + coordinated",Group=group,Age=age,
                                     Go=go,Window=deadline-go,Threshold=THRESHOLD_OFFSET,
                                     **{name:v[j] for name,v in stats.items()}) for j,age in enumerate(chunk))
    crossings, curves = times42(pd.DataFrame(rows),["Seed","Go","Window"],READOUTS)
    return curves, crossings


def transfer_curves():
    ages = np.arange(0,FEEDBACK41+1,8)
    all_margins,success,terms = [],[],[]
    for donor,seed in enumerate(EVAL_SEEDS):
        task,memory,noise,weights = second_introduction(donor)
        probability, response, margin = [],[],[]
        for chunk in np.array_split(ages,6):
            fitted, evidence = trace43(task,memory[chunk],weights,noise[:100])
            stats = statistics43(fitted,task["target"])
            probability.append(stats["Correct"][:,:,0])
            response.append(stats["Response"][:,:,0])
            margin.append(evidence.mean(-1))
        p,r,e = np.concatenate(probability,axis=1),np.concatenate(response,axis=1),np.concatenate(margin)
        all_margins.append(e)
        success.append(p)
        accuracy = p/r
        report_term = (r[1]-r[0]) * accuracy.mean(axis=0)
        choice_term = (accuracy[1]-accuracy[0]) * r.mean(axis=0)
        terms.append((seed,1.5,np.interp(1.5,e,report_term),np.interp(1.5,e,choice_term)))
    return (ages,np.stack(all_margins),np.stack(success,axis=1),
            pd.DataFrame(terms,columns=["Seed","Margin","Report term","Choice term"]))


@lru_cache(maxsize=1)
def static_regulators():
    development = []
    target_report = []
    for i,seed in enumerate(EVAL_SEEDS):
        offset = DEV_SEED43+1009*i
        task = scenes41(NDEV43,offset+61,i,1)
        training = scenes41(FEEDBACK41,offset+103,i,1)
        _,first_memory,policy = first_introduction(i)
        memory = memory_steps41(first_memory[-1],training)[DEVELOPMENT_AGES]
        noise = innovations(offset+419,(HORIZON43,NDEV43,2))
        out,_ = trace43(task,memory,[policy[-1]],noise)
        target_report.append((reports43(out)[0]>=0).mean())
        development.append((task,memory,noise))

    def score(dynamics,thresholds):
        rows = []
        for start in range(0,len(dynamics),6):
            batch = dynamics[start:start+6]
            policies = static_params43([(*x,0.) for x in batch])
            for task,memory,noise in development:
                out,_ = trace43(task,memory,policies,noise)
                for offset in thresholds:
                    choice,_ = reports43(out,offset=offset)
                    correct = (choice==task["target"]).mean((1,2,3))
                    report = (choice>=0).mean((1,2,3))
                    rows.extend((*p,offset,c,r) for p,c,r in zip(batch,correct,report))
        return pd.DataFrame(rows,columns=knobs43+["Correct","Response"])

    coarse = score(list(product((-.50,0.,.50),(-.50,0.,.50),(-.45,0.,.35,.61))),np.linspace(-.24,.24,7))
    winner = best43(coarse)
    center = winner[knobs43[:3]].to_numpy(float)
    limits = np.asarray(LIMITS40[:3])-.009
    refined = list(dict.fromkeys(tuple(np.round(np.clip(center+z,-limits,limits),4))
                                  for z in product((-.12,0.,.12),repeat=3)))
    fine = score(refined,np.unique(np.r_[np.linspace(-.245,.245,11),winner["threshold offset"]]))
    winner = best43(pd.concat([coarse,fine],ignore_index=True))
    matched = score([tuple(winner[knobs43[:3]])],np.linspace(-.25,.25,51))
    matched = matched.groupby(knobs43,as_index=False)[["Correct","Response"]].mean()
    matched["Mismatch"] = abs(matched.Response-np.mean(target_report))
    closest = matched.sort_values(["Mismatch","Correct"],ascending=[True,False]).iloc[0]
    return static_params43([winner[knobs43].to_numpy(float),closest[knobs43].to_numpy(float)])


def static_control():
    _, matched = static_regulators()
    rows = []
    for i,seed in enumerate(EVAL_SEEDS):
        task,memory,noise,weights = second_introduction(i)
        out,_ = trace43(task,memory[DEVELOPMENT_AGES],[weights[1],matched],noise)
        stats = statistics43(out,task["target"])
        for j,model in enumerate(("Reused","Report-matched static")):
            rows.append((seed,model,stats["Correct"][j].mean(),stats["Response"][j].mean()))
    return pd.DataFrame(rows,columns=["Seed","Model","Correct","Response"])

