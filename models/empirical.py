from itertools import product

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d

from .channels import model40, native40, obs40
from .regulation import innovations
from .transfer import BASE41

Q41 = np.array([0.0, 0.035, 0.07, 0.12, 0.19, 0.27, 0.36, 0.49, 0.65, 0.83, 1.02])
P41 = np.array([-0.56, -0.34, -0.17, 0.0, 0.17, 0.34, 0.56])
A41 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
M41 = np.array([0.0, 0.5, 1.0])
RTB41 = np.array([180, 195, 215, 235, 250, 265, 285, 310, 340, 375, 420, 470, 530, 650, 900, 1300, 3000], float)
R41 = len(RTB41) - 1

def raw_trial_history41(x, frozen=False):
    reveal = np.zeros(6)
    competitor = np.zeros((6, 6))
    all_exp = []
    other_exp = []
    for key in x[['cue identity', 'left', 'right', 'informative_logged', 'feedback']].itertuples(index=False, name=None):
        cue, left, right, valid, feedback = key
        foil = right if left == cue else left
        all_exp.append(reveal[cue])
        other_exp.append(competitor[cue, foil])
        if valid and (not frozen or feedback < 200):
            reveal[cue] += 1
            competitor[cue, foil] += 1
    return (np.asarray(all_exp), np.asarray(other_exp))

def trial_margins41(x, known, age_scale, counts):
    seen, pair = counts
    progress = -np.expm1(-seen / age_scale)
    attenuation = -np.expm1(-pair / (0.66 * age_scale))
    efficacy = 0.08 + 0.78 * progress + 0.14 * attenuation
    mix = 1.0 - 0.14 * x['mix'].to_numpy()
    strength = known * np.where(x.Novel, efficacy, 1.0) * mix
    left = (x['cue identity'] == x.left).to_numpy()
    margin = np.where(left, strength, -strength)
    return (margin, np.where(x.Novel, progress, 0.0))

def observed_rtb41(rt):
    return np.searchsorted(RTB41, rt, side='right').clip(1, R41) - 1

def clock_probs41(left, right, offset, tail):
    midpoint = (RTB41[:-1] + RTB41[1:]) * 0.5
    shifted = observed_rtb41(midpoint + offset)
    result = []
    for m in (left, right):
        ret = np.zeros_like(m)
        for i, j in enumerate(shifted):
            ret[:, j] += m[:, i]
        ret = gaussian_filter1d(ret, 0.7, axis=1, mode='reflect')
        ret = (1 - tail) * ret + tail * ret.sum(1, keepdims=True) / R41
        result.append(ret)
    return result

def likelihood41(x, pred, offset, tail, lapse, *, mode):
    l, r, o, _ = pred
    l, r = clock_probs41(l, r, offset, tail)
    a = l + r
    scale = a.sum(-1)
    l = (1 - lapse) * l + 0.5 * lapse * a
    r = (1 - lapse) * r + 0.5 * lapse * a
    y = x['target side'].to_numpy() == 1
    pcorrect = np.where(y, r.sum(1), l.sum(1))
    pwrong = scale - pcorrect
    probability = np.where(x.correct.eq(1), pcorrect, pwrong)
    measured = x.rt.notna().to_numpy()
    valid_choice = x.choice_valid.to_numpy()
    rr = observed_rtb41(x.rt.fillna(180).to_numpy())
    allrt = a[np.arange(len(a)), rr] / scale.clip(1e-08, None)
    rawrt = np.where(y[:, None], r, l)[np.arange(len(a)), rr]
    rawfoil = np.where(y[:, None], l, r)[np.arange(len(a)), rr]
    joint = np.where(x.correct.eq(1), rawrt, rawfoil)
    lossrt = -np.log(allrt.clip(1e-06, 1.0))
    lossc = -np.log(probability.clip(1e-06, 1.0))
    lossj = np.where(valid_choice, np.where(measured, -np.log(joint.clip(1e-06, 1.0)), lossc), np.where(x.omission, -np.log(o.clip(1e-06, 1.0)), lossrt))
    if mode == 'rt':
        return float(lossrt[measured].mean())
    if mode == 'joint':
        use = valid_choice | x.omission.to_numpy()
        return float(lossj[use].mean())
    return dict(target=pcorrect, foil=pwrong, omission=o, rtloss=lossrt, choiceloss=lossc, jointloss=lossj, predicted_rt=a @ ((RTB41[:-1] + RTB41[1:]) * 0.5) / scale.clip(1e-08, None), anticipation=(a * ((RTB41[:-1] + RTB41[1:])[None, :] * 0.5 < x.Gate.to_numpy()[:, None])).sum(1).clip(0, 1), conditional=pcorrect / scale.clip(1e-08, None))

def paired_interval41(frame, values, seed=41939):
    tab = frame.assign(contribution=np.asarray(values))
    parts = []
    for _, x in tab.groupby('date', sort=False):
        b = x.groupby('block').contribution.agg(['sum', 'size']).to_numpy()
        parts.append(b)
    rng = np.random.default_rng(seed)
    res = sum((b[rng.integers(0, len(b), size=(900, len(b)))].sum(1) for b in parts))
    return np.quantile(res[:, 0] / res[:, 1], [0.025, 0.975])

def predict42(banks,name, x, drive, pace, counts, access=0.0, pre=None):
    margin, adapt = trial_margins41(x, drive, pace, counts)
    physical = np.sign(margin)
    p = 0.07 * (1 - 2 * x['Previous side'].fillna(0.5).to_numpy())
    if pre is not None:
        p = 0.15 * np.tanh(np.nan_to_num(pre))
    b = banks['Memory 900' if name == 'Wrong access 900' else name]
    output = 0.0
    for sign, frac in ((physical, 1 - access * x.Novel.to_numpy()), (-physical, access * x.Novel.to_numpy())):
        if not np.any(frac):
            continue
        for offset, weight in ((-0.24, 0.25), (0.0, 0.5), (0.24, 0.25)):
            bias = ((p + offset) * sign).clip(P41[0], P41[-1])
            v = b(np.column_stack((adapt, x['mix'], np.abs(margin).clip(0, Q41[-1]), bias)))
            pos = sign[:, None] > 0
            left = np.where(pos, v[:, :R41], v[:, R41:2 * R41])
            right = np.where(pos, v[:, R41:2 * R41], v[:, :R41])
            spatial = v[:, N_HISTOGRAM:N_HISTOGRAM + len(NEURAL_WINDOWS)] * sign[:, None]
            shared = v[:, N_HISTOGRAM + len(NEURAL_WINDOWS):]
            output += weight * frac[:, None] * np.column_stack((left, right, v[:, 2 * R41], spatial, shared))
    return (output[:, :R41], output[:, R41:2 * R41], output[:, 2 * R41], output[:, N_HISTOGRAM:])

def ridge42(x, y, p):
    return np.linalg.solve(x.T @ x + np.diag([1e-09] + [float(p)] * (x.shape[1] - 1)), x.T @ y)

EMPIRICAL_MODELS = ("Memory 465","Memory 900","Wrong access 900","Threshold 900","Coordinated 900")
NEURAL_WINDOWS = ((0,75),(75,100),(100,175),(100,150),(150,200),(200,250),(250,300))
N_HISTOGRAM = 2*R41+1


def response_banks(threshold_policy,coordinated_policy):
    policies = {"Memory":BASE41,"Threshold":threshold_policy,
                "Coordinated":coordinated_policy}
    n_draws = 96
    eps = innovations(424060,(180,n_draws//2,2))
    eps = torch.cat((eps,eps.flip(-1)),axis=1)
    rng = np.random.default_rng(424080)
    total = np.tile(rng.normal(.90,.08,n_draws//2).clip(.69,1.17),2)
    q0,p0 = np.meshgrid(Q41,P41,indexing="ij")
    count = q0.size
    drive,prep = (np.repeat(grid.ravel(),n_draws) for grid in (q0,p0))
    total = np.tile(total,count)
    noise = eps.repeat(1,count,1)
    banks = {}
    for label in EMPIRICAL_MODELS:
        if label.startswith("Wrong"):
            continue
        name,horizon = label.split()
        horizon = int(horizon)
        shape = (len(A41),len(M41),len(Q41),len(P41))
        values = np.empty((*shape,N_HISTOGRAM+2*len(NEURAL_WINDOWS)),np.float32)
        for j,age in enumerate(A41):
            for k,mix in enumerate(M41):
                parameters = np.asarray(policies[name],np.float32)*age
                obs = obs40(prep,total,drive,go=180.,mix=mix,deadline=horizon)
                path = model40(obs,parameters,noise[:93])
                if horizon == 900:
                    schedule = np.pad(path["coefs"],((0,87),(0,0),(0,0)),mode="edge")
                    path = model40(obs,parameters,noise,options={"replay":torch.as_tensor(schedule)})
                side,rt = native40(path)
                side = side.reshape(count,n_draws)
                latency = (rt+180).reshape(count,n_draws)
                hist = np.zeros((count,2,R41))
                for trial in range(count):
                    for response in (0,1):
                        hist[trial,response] = np.histogram(latency[trial,side[trial]==response],bins=RTB41)[0]/n_draws
                rates = path["rates"]
                differential = rates[...,0]-rates[...,1]-prep
                common = rates.sum(-1)-total
                activity = [a[lo//5:hi//5].mean(0).reshape(count,n_draws).mean(-1)
                            for a in (differential,common) for lo,hi in NEURAL_WINDOWS]
                values[j,k] = np.column_stack((hist.reshape(count,-1),(side<0).mean(1),*activity)
                                             ).reshape(*shape[2:],-1)
        banks[label] = RegularGridInterpolator((A41,M41,Q41,P41),values,bounds_error=False,fill_value=None)
    return banks


def forecast_behavior(trials,threshold_policy,coordinated_policy):
    banks = response_banks(threshold_policy,coordinated_policy)
    summary, fits = [],{}
    for episode,data in trials.groupby("episode",sort=False):
        data = data.sort_values(["date","native"])
        novel = data.Early.to_numpy()
        familiar = data["Old first day"].to_numpy()
        counts = raw_trial_history41(data)
        frozen = tuple(item[familiar] for item in counts)
        recent = tuple(item[novel] for item in counts)
        initial, lapse = {},{}
        old = data.loc[familiar]
        earlier = data.day.eq(1) & data.native.lt(0) & data.cohort.eq("Familiar") & data.lateral
        familiar_endings = data.loc[earlier,"outcome"]
        fix = familiar_endings.eq("Fixation break").mean()
        unmapped = familiar_endings.isin(["Other","Unmapped","Sub180"]).mean()
        mass = 1-fix-unmapped
        # The acquisition-only RT fit is shared by the alternatives at each horizon.
        for horizon in (465,900):
            model = f"Memory {horizon}"
            options = []
            for drive in (.14,.23,.33,.46,.61,.80):
                p = predict42(banks,model,old,drive,200.,frozen)
                for offset,tail in product((-10.,0.,10.,20.,35.,50.),(.025,.075,.15)):
                    options.append((likelihood41(old,p,offset,tail,0.,mode="rt"),drive,offset,tail))
            _,drive,offset,tail = min(options)
            p = predict42(banks,model,old,drive,200.,frozen)
            lapse[horizon] = min((likelihood41(old,p,offset,tail,k,mode="joint"),k)
                                 for k in (0.,.02,.05,.10,.16))[1]
            initial[horizon] = drive,offset,tail

        for model in EMPIRICAL_MODELS:
            horizon = int(model.split()[-1])
            drive,offset,tail = initial[horizon]
            calibration = data.loc[novel]
            options = []
            access = (0.,.04,.08,.12,.20,.30) if model=="Wrong access 900" else (0.,)
            for pace,wrong in product((20.,35.,55.,85.,130.,200.,310.,480.,750.,1200.,1900.),access):
                p = predict42(banks,model,calibration,drive,pace,recent,wrong)
                options.append((likelihood41(calibration,p,offset,tail,lapse[horizon],mode="rt"),pace,wrong))
            _,pace,wrong = min(options)
            fits[episode,model] = drive,pace,wrong
            keep = data.Later.to_numpy()
            held = data.loc[keep]
            p = predict42(banks,model,held,drive,pace,tuple(item[keep] for item in counts),wrong)
            out = likelihood41(held,p,offset,tail,lapse[horizon],mode="all")
            nll = np.where(held.choice_valid|held.omission,out["jointloss"]-np.log(max(mass,1e-6)),
                           -np.log(np.clip(np.where(held.outcome.eq("Fixation break"),fix,unmapped),1e-6,1.)))
            summary.append((episode,model,len(held),nll.mean(),held.outcome.eq("Foil").mean(),
                            out["foil"].mean()*mass,held.omission.mean(),out["omission"].mean()*mass))
    columns = ["episode","Model","N","NLL","Actual foil","Predicted foil","Actual omission","Predicted omission"]
    return pd.DataFrame(summary,columns=columns),banks,fits


def forecast_spatial(trials,axes,banks,fits):
    """Map simulated activity to familiar-trained population axes at 100–150 ms."""
    rows = []
    win = NEURAL_WINDOWS.index((100,150))
    for (episode,date,region),data in axes.groupby(["episode","date","region"]):
        q = data.sort_values("native")
        train = (q.Split.eq("Earlier familiar") & q.cohort.isin(["Familiar","Mixed familiar"])).to_numpy()
        test = (q.Split.eq("Held") & q.cohort.isin(["Pure novel","Mixed novel"]) & q.feedback.ge(200)).to_numpy()
        if min(train.sum(),test.sum()) < 20:
            continue
        all_trials = trials.loc[trials.episode.eq(episode)].sort_values(["date","native"])
        indexes = pd.Index(all_trials.id).get_indexer(q.id)
        prepared = all_trials.iloc[indexes]
        counts = tuple(x[indexes] for x in raw_trial_history41(all_trials))
        response = q[["Spatial","Shared"]].to_numpy()
        scales = np.array([.25,.20])

        def design(model):
            drive,pace,wrong = fits[episode,model]
            activity = predict42(banks,model,prepared,drive,pace,counts,wrong)[-1][:,[win,win+len(NEURAL_WINDOWS)]]
            return np.column_stack((np.ones(len(q)),activity/scales))

        calibration = design("Memory 900")
        ix = np.flatnonzero(train)
        split = int(.72*len(ix))
        leader,validation = ix[:split],ix[split:]
        alternatives = ([[0],[0]],[[0,1],[0,2]],[[0,1,2],[0,1,2]])

        def estimate(index,fields):
            coef = np.zeros((3,2))
            for j,cols in enumerate(fields):
                coef[cols,j] = ridge42(calibration[index][:,cols],response[index,j],.10*len(index))
            return coef

        support = response[leader].var(0).clip(.04,None)
        fields = min(alternatives,key=lambda fields: (((calibration[validation]@estimate(leader,fields)
                     -response[validation])**2).mean(0)/support).mean())
        estimated = design("Wrong access 900")[test]@estimate(ix,fields)
        delta = (estimated[:,0]-response[test,0])**2-(response[train,0].mean()-response[test,0])**2
        rows.append(q.loc[test,["episode","date","region","native"]].assign(block=q.native//80,delta=delta))
    records = []
    for key,group in pd.concat(rows).groupby(["episode","region"]):
        records.append((*key,len(group),group.delta.mean(),*paired_interval41(group,group.delta)))
    return pd.DataFrame(records,columns=["episode","region","N","Delta MSE","Low","High"])
