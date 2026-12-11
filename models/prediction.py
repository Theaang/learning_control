from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .regulation import MEM_SEEDS, innovations
from .association import donor_memories, initialize_memories
from .transfer import (EVAL_SEEDS, SWEEP_AGES, HORIZON43, FEEDBACK41, BASE41, warm_mask41,
    fit_policies41, memory41, memory_steps41, scenes41, first_introduction, second_introduction,
    reports43, trace43, statistics43, BIAS43, TOTAL43, static_regulators)

PRIMARY = ("Fixed", "Reused")

def align_margin43(frame, group, metrics, grid):
    rows = []
    for labels, g in frame.groupby(group, sort=False):
        g = g.sort_values('Age')
        x = g.Margin.to_numpy()
        samples = {metric: np.interp(grid, x, g[metric], left=np.nan, right=np.nan) for metric in metrics}
        row = dict(zip(group, labels if isinstance(labels, tuple) else (labels,)))
        rows.append(pd.DataFrame({**row, 'Margin': grid, **samples}))
    return pd.concat(rows, ignore_index=True)

def response_observations43(task, mem, eps, weights):
    rows = []
    for ages in np.array_split(SWEEP_AGES, 6):
        out, m = trace43(task, mem[ages], weights, eps)
        choice, _ = reports43(out)
        correct = (choice == task['target'])[:, :, 0]
        n = len(task['target'])
        for k, name in enumerate(PRIMARY):
            for a, age in enumerate(ages):
                direction = 1 - 2 * task['target']
                rows.append(pd.DataFrame({'Model': name, 'Age': age, 'Trial': np.arange(n), 'Margin': m[a], 'Bias': direction * task['d0'], 'Total': task['s0'], 'Clarity': task['gain'], 'Correct': correct[k, a]}))
    return pd.concat(rows, ignore_index=True)

def features43(q, include_state, include_clarity):
    e = q.Margin.to_numpy() / 2.0
    features = [e, *[np.maximum(e - k, 0.0) for k in (0.4, 0.8, 1.4, 2.0)]]
    if include_state:
        b = q.Bias.to_numpy() / 0.35
        s = (q.Total.to_numpy() - 0.93) / 0.09
        features.extend([b, b * b, s, b * e, b * np.maximum(e - 0.8, 0.0), s * e])
    if include_clarity:
        c = (q.Clarity.to_numpy() - 0.088) / 0.02
        features.extend([c, c * e, c * b])
    return np.column_stack(features)


def assignment(donor,replicate):
    if replicate == 0:
        return EVAL_SEEDS[donor],430701+1009*donor
    slot = 5*(replicate-1)+donor
    return 43_100_000+100_000*slot,71_000_000+1009*slot


def paired_features(frame):
    fixed,reused = (frame.loc[frame.Model.eq(model)] for model in PRIMARY)
    columns = ("Margin","Bias","Total","Clarity")
    return fixed[list(columns)].reset_index(drop=True),np.stack([fixed.Correct.to_numpy(),reused.Correct.to_numpy()])


def simulate_learning_history(design):
    donor,replicate = design
    seed,dev_seed = assignment(donor,replicate)
    if replicate == 0:
        _,first,regulator = first_introduction(donor)
        first_memory, reused = first[-1], regulator[-1]
    else:
        training = scenes41(FEEDBACK41,seed,donor,0)
        first = memory_steps41(memory41(donor),training)
        fitted,_ = fit_policies41(training,first,BASE41[None],warm_mask41[None],seed,("learning",))
        first_memory, reused = first[-1],fitted[-1,0]
    weights = np.stack((BASE41,reused))
    data = []
    for task_seed,train_seed,noise_seed in ((dev_seed+61,dev_seed+103,dev_seed+419),
                                            (seed+7733+764,seed+7733,seed+7750)):
        task = scenes41(300,task_seed,donor,1)
        training = scenes41(FEEDBACK41,train_seed,donor,1)
        memory = memory_steps41(first_memory,training)
        noise = innovations(noise_seed,(HORIZON43,300,2))
        data.append(paired_features(response_observations43(task,memory,noise,weights)))
    return seed,MEM_SEEDS[donor],replicate,*data


def forecast_curves(runs, *, state=True, clarity=True, separate=True):
    rows = []
    for donor in MEM_SEEDS:
        training = [run for run in runs if run[1]!=donor]
        held = [run for run in runs if run[1]==donor]
        x = features43(pd.concat([run[3][0] for run in training],ignore_index=True),state,clarity)
        y = np.concatenate([run[3][1] for run in training],axis=1)
        if separate:
            models = [LogisticRegression(C=1.,max_iter=400).fit(x,target) for target in y]
        else:
            pooled = LogisticRegression(C=1.,max_iter=400).fit(np.concatenate([x,x]),y.ravel())
            models = [pooled,pooled]
        for seed,_,_,_,(data,labels) in held:
            features = features43(data,state,clarity)
            for j,model in enumerate(PRIMARY):
                predicted = models[j].predict_proba(features)[:,1].reshape(len(SWEEP_AGES),-1)
                actual = labels[j].reshape(predicted.shape)
                rows.append(pd.DataFrame(dict(Seed=seed,Donor=donor,Model=model,Age=SWEEP_AGES,
                    Correct=actual.mean(1),Predicted=predicted.mean(1))))
    return pd.concat(rows,ignore_index=True)


def independent_forecast(replicates=20,workers=5):
    design = list(product(range(len(MEM_SEEDS)),range(replicates)))
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_memories,initargs=(donor_memories(),)) as pool:
        runs = list(pool.map(simulate_learning_history,design))
    with threadpool_limits(limits=1):
        curves = forecast_curves(runs)
        originals = [run for run in runs if run[2]==0]
        comparisons = []
        for name,flags in (("Pooled evidence",dict(state=False,clarity=False,separate=False)),
                           ("Regulation-specific evidence",dict(state=False,clarity=False)),
                           ("Regulation-specific state + clarity",dict())):
            q = forecast_curves(originals,**flags)
            error = (q.Predicted-q.Correct).abs().groupby(q.Model).mean()
            comparisons.append(error.rename(name))
    return curves,pd.DataFrame(comparisons)


def evidence_landscapes():
    static,_ = static_regulators()
    rows = []
    names = ("Fixed","Optimized static","Reused")
    for i,seed in enumerate(EVAL_SEEDS):
        task,memory,noise,weights = second_introduction(i)
        for ages in np.array_split(SWEEP_AGES,9):
            out,evidence = trace43(task,memory[ages],[weights[0],static,weights[1]],noise,
                                     biases=BIAS43,total=TOTAL43)
            choice,_ = reports43(out,250,215)
            p = (choice==task["target"]).mean(-1)
            for j,name in enumerate(names):
                for k,bias in enumerate(BIAS43):
                    rows.append(pd.DataFrame(dict(Seed=seed,Model=name,Age=ages,Margin=evidence.mean(-1),
                                                   Correct=p[j,:,k],**{"Initial bias":bias})))
    return align_margin43(pd.concat(rows,ignore_index=True),["Seed","Model","Initial bias"],
                          ["Correct"],np.r_[np.linspace(0,5,101),5.2])

