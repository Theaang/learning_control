from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from .association import donor_memories, initialize_memories
from .channels import D, COMMON, INPUT, REPORT, delayed40, features40, model40, reports40, simulate40, task_loss40
from .regulation import F, GO, MEM_SEEDS, behavior, clock, combine, innovations, n_steps, regime_masks, trial_batch

BASIS = {"Switch":(0,4,F), "Compact adaptive":(0,4,8), "Adaptive":tuple(range(F+1))}
HEADS = {"2 channels":(D,INPUT), "4 channels":(D,COMMON,INPUT,REPORT)}
CONTROLLERS = [(family,head) for head in HEADS for family in BASIS]
TRAINING_BATCH, TRAINING_UPDATES = 64, 200
DEVELOPMENT_TRIALS, TEST_TRIALS = 2200, 1800
REPORT_TARGET = .67
THRESHOLD_OFFSETS = np.linspace(-.34,.34,137)


def features(d,s,raw,last,token,active,seen,now,elapsed,mix):
    return torch.cat((features40(d,s,raw,last,token,active,seen,now,elapsed,mix),seen[...,None]),dim=-1)


def train_pair(design):
    seeds,donors = design
    masks = np.zeros((len(CONTROLLERS),4,F+1),np.float32)
    for j,(model,head) in enumerate(CONTROLLERS):
        masks[j][np.ix_(HEADS[head],BASIS[model])] = 1
    mask = torch.as_tensor(masks)[None]
    params = torch.nn.Parameter(torch.zeros((len(seeds),*masks.shape)))
    optimizer = torch.optim.Adam([params],lr=.023)
    for step in range(1,TRAINING_UPDATES+1):
        tasks = combine([trial_batch(TRAINING_BATCH,seed+13_861*step,donor)
                         for seed,donor in zip(seeds,donors)])
        obs = tuple(x[:,None] for x in delayed40(tasks))
        noise = torch.stack([innovations(seed+14_231*step,(n_steps,TRAINING_BATCH,2))
                             for seed in seeds],dim=1)[:,:,None]
        target = torch.as_tensor(1-2*tasks["target"][:,None],dtype=torch.float32)
        weights = params*mask
        response = simulate40(obs,weights,noise,options={"feature_map":features})
        cost = task_loss40(response,target,(.75,.25,.10,.32,0.)).mean(-1)
        cost = cost + .0025*weights.square().sum((-1,-2))
        optimizer.zero_grad(set_to_none=True)
        cost.sum().backward()
        torch.nn.utils.clip_grad_value_(params,2.)
        optimizer.step()
    return (params*mask).detach().numpy()


def source_switch_results(replicates=10,workers=5):
    n = 10*replicates
    seeds = np.r_[np.arange(46101,46111),np.arange(146_101,146_101+n-10)]
    donors = np.tile(MEM_SEEDS,2*replicates)
    development = np.r_[4_603_001+127*np.arange(10),9_460_301+127*np.arange(n-10)]
    tests = np.r_[4_606_001+127*np.arange(10),10_460_601+127*np.arange(n-10)]
    groups = zip(seeds.reshape(-1,10),donors.reshape(-1,10))
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_memories,initargs=(donor_memories(),)) as pool:
        weights = np.concatenate(list(pool.map(train_pair,groups)))

    rows = []
    for donor,start,policy in zip(donors,development,weights):
        task = trial_batch(DEVELOPMENT_TRIALS,start,donor)
        noise = innovations(start+27,(n_steps,DEVELOPMENT_TRIALS,2))
        out = model40(delayed40(task),policy,noise[:,None],options={"feature_map":features})
        keep = regime_masks(task)["Corrective"]
        rates = out["rates"][GO//5:,:,keep]
        theta = out["threshold"][GO//5:,:,keep]
        for offset in THRESHOLD_OFFSETS:
            side,_ = reports40(rates,theta+offset,GO,clock.end_ms,time_shift=GO)
            for j,(family,head) in enumerate(CONTROLLERS):
                rows.append((family,head,offset,(side[j]>=0).mean(),(side[j]==task["target"][keep]).mean()))
    keys = ["Family","Channels","Offset"]
    dev = pd.DataFrame(rows,columns=[*keys,"Report","Correct"]).groupby(keys,as_index=False).mean()
    dev["Mismatch"] = abs(dev.Report-REPORT_TARGET)
    selected = dev.sort_values(["Mismatch","Correct"],ascending=[True,False]).drop_duplicates(keys[:2])
    locked = np.array([selected.set_index(keys[:2]).loc[m,"Offset"] for m in CONTROLLERS],np.float32)

    rows = []
    for seed,donor,start,policy in zip(seeds,donors,tests,weights):
        task = trial_batch(TEST_TRIALS,start,donor)
        noise = innovations(start+51,(n_steps,TEST_TRIALS,2))
        groups = regime_masks(task)
        enhanced = dict(task,q1=task["q1"]*np.where(task["source"]<0,1.8,1.))
        for regime,scenario in (("Original",task),("Stronger distractor",enhanced)):
            out = model40(delayed40(scenario),policy,noise[:,None],options={"feature_map":features})
            side,rt = reports40(out["rates"],out["threshold"]+locked[:,None],out["go"],out["deadline"])
            for j,(family,head) in enumerate(CONTROLLERS):
                for group in ("Corrective","Distractor"):
                    result = behavior((side[j],rt[j]),task["target"],groups[group])
                    rows.append((seed,donor,regime,head,group,family,result["Correct"]))
    reports = pd.DataFrame(rows,columns=["Seed","Donor","Regime","Channels","Group","Family","Correct"])
    comparisons = []
    for key,group in reports.groupby(["Regime","Channels","Group"]):
        pair = group.pivot(index=["Seed","Donor"],columns="Family",values="Correct")
        delta = 100*(pair.Adaptive-pair.Switch).groupby("Donor").mean()
        radius = t.ppf(.975,len(delta)-1)*delta.std()/np.sqrt(len(delta))
        comparisons.append((*key,delta.mean(),delta.mean()-radius,delta.mean()+radius))
    return pd.DataFrame(comparisons,columns=["Regime","Channels","Group","Mean","Low","High"])
