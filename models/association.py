from functools import lru_cache
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


N_OBJECTS = 8
FAMILIAR = np.arange(5)
NOVEL = np.arange(5, 8)
TRAIN_DELAYS = (2, 4, 6)
LONG_DELAYS = (9, 12)
ITEM_WIDTH = N_OBJECTS + 2
OBJECT_SLICES = (slice(0, ITEM_WIDTH), slice(ITEM_WIDTH, 2 * ITEM_WIDTH))
CUE_SLICE = slice(2 * ITEM_WIDTH, 2 * ITEM_WIDTH + N_OBJECTS)
SHOW, QUERY, GO = range(CUE_SLICE.stop, CUE_SLICE.stop + 3)
INPUT_SIZE = GO + 1
locations = np.array(list(product(np.arange(-3, 4) / 3, repeat=2)), dtype=np.float32)
layout_indices = np.array([(i, j) for i, j in combinations(range(len(locations)), 2) if np.linalg.norm(locations[i] - locations[j]) >= 0.6])
split_rng = np.random.default_rng(617)
train_idx, dev_idx, test_idx = np.split(split_rng.permutation(len(layout_indices)), [int(0.7 * len(layout_indices)), int(0.85 * len(layout_indices))])
train_layouts, dev_layouts, test_layouts = [locations[layout_indices[idx]] for idx in (train_idx, dev_idx, test_idx)]

@dataclass(frozen=True)
class Episodes:
    objects: np.ndarray
    positions: np.ndarray
    cue: np.ndarray
    target_index: np.ndarray
    delay: np.ndarray

    def __len__(self):
        return len(self.cue)

    def __getitem__(self, item):
        return Episodes(self.objects[item], self.positions[item], self.cue[item], self.target_index[item], self.delay[item])

    @property
    def target(self):
        return self.positions[np.arange(len(self)), self.target_index]

    @property
    def foil(self):
        return self.positions[np.arange(len(self)), 1 - self.target_index]

def generate(n, rng, layouts, inverse_cues, target_group, foil_group, delays=TRAIN_DELAYS):
    cycle = np.stack([rng.permutation(target_group) for _ in range((n + len(target_group) - 1) // len(target_group))])
    target = cycle.ravel()[:n]
    alternatives = {int(obj): foil_group[foil_group != obj] for obj in target_group}
    foil = np.array([rng.choice(alternatives[obj]) for obj in target])
    order = rng.integers(0, 2, size=n)
    objects = np.empty((n, 2), dtype=int)
    objects[np.arange(n), order] = target
    objects[np.arange(n), 1 - order] = foil
    positions = layouts[rng.integers(len(layouts), size=n)].copy()
    reverse = rng.random(n) < 0.5
    positions[reverse] = positions[reverse, ::-1]
    return Episodes(objects, positions, inverse_cues[target], order, rng.choice(delays, size=n))

def both_targets(episodes, inverse_cues):
    foil_identity = episodes.objects[np.arange(len(episodes)), 1 - episodes.target_index]
    return Episodes(np.concatenate((episodes.objects, episodes.objects)), np.concatenate((episodes.positions, episodes.positions)), np.concatenate((episodes.cue, inverse_cues[foil_identity])), np.concatenate((episodes.target_index, 1 - episodes.target_index)), np.concatenate((episodes.delay, episodes.delay)))

def encode(episodes):
    n = len(episodes)
    rows = np.arange(n)
    query_at = episodes.delay + 1
    go_at = query_at + 2
    x = np.zeros((n, int(go_at.max()) + 1, INPUT_SIZE), dtype=np.float32)
    for slot, block in enumerate(OBJECT_SLICES):
        x[rows, 0, block.start + episodes.objects[:, slot]] = 1
        x[:, 0, block.stop - 2:block.stop] = episodes.positions[:, slot]
    x[:, 0, SHOW] = 1
    x[rows, query_at, CUE_SLICE.start + episodes.cue] = 1
    x[rows, query_at, QUERY] = 1
    x[rows, go_at, GO] = 1
    return torch.from_numpy(x)

def make_lineage(seed, *, development=False):
    rng = np.random.default_rng(seed)
    mapping = np.r_[rng.permutation(FAMILIAR), rng.permutation(NOVEL)]
    inverse = np.argsort(mapping)
    eval_pool = dev_layouts if development else test_layouts
    probes = {'Familiar': both_targets(generate(192, rng, eval_pool, inverse, FAMILIAR, FAMILIAR), inverse), 'Long delay': both_targets(generate(192, rng, eval_pool, inverse, FAMILIAR, FAMILIAR, LONG_DELAYS), inverse), 'Novel': both_targets(generate(192, rng, eval_pool, inverse, NOVEL, NOVEL), inverse)}
    mixed = both_targets(generate(384, rng, eval_pool, inverse, NOVEL, FAMILIAR), inverse)
    probes['Mixed novel'] = mixed[:384]
    probes['Mixed familiar'] = mixed[384:]

    def training(n, new):
        group = NOVEL if new else FAMILIAR
        return generate(n, rng, train_layouts, inverse, group, group)
    return (probes, training)


class AssociativeChoice(nn.Module):

    def __init__(self):
        super().__init__()
        self.cue_to_identity = nn.Parameter(torch.zeros(N_OBJECTS, N_OBJECTS))

    def bindings(self, inputs):
        at_show = inputs[:, :, SHOW:SHOW + 1]
        scene = (inputs[:, :, :CUE_SLICE.start] * at_show).sum(dim=1)
        return scene.reshape(len(inputs), 2, ITEM_WIDTH)

    def forward(self, inputs):
        at_query = inputs[:, :, QUERY:QUERY + 1]
        cue = (inputs[:, :, CUE_SLICE] * at_query).sum(dim=1)
        identities = self.bindings(inputs)[:, :, :N_OBJECTS]
        return torch.einsum('bi,bsi->bs', cue @ self.cue_to_identity, identities)

    @torch.no_grad()
    def report(self, inputs, *, generator):
        choice = torch.multinomial(self(inputs).softmax(dim=1), 1, generator=generator).squeeze(1)
        coordinates = self.bindings(inputs)[torch.arange(len(inputs)), choice, -2:]
        return (choice, coordinates)
BATCH_SIZE = 64
PRETRAIN_STEPS = 2000
N_FEEDBACK = 512
BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, N_FEEDBACK)
SEEDS = (6111, 6112, 6113, 6114, 6115)
FAMILIAR_RATE, NOVEL_RATE = (0.012, 0.05)

def lateralized(episodes):
    return episodes[episodes.positions[:, 0, 0] * episodes.positions[:, 1, 0] < 0]

@torch.no_grad()
def read_logits(model, probe_inputs):
    return {name: model(x).cpu().numpy().copy() for name, x in probe_inputs.items()}


def update(model, optimizer, inputs, target):
    optimizer.zero_grad(set_to_none=True)
    F.cross_entropy(model(inputs), target).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()


@lru_cache(maxsize=6)
def fit_association(seed, development=False, novel=True):
    torch.set_num_threads(1)
    episodes, sample = make_lineage(seed, development=development)
    probes = {kind: lateralized(episodes[kind]) for kind in ("Familiar", "Novel")}
    familiar = sample(PRETRAIN_STEPS * BATCH_SIZE, False)
    feedback = sample(N_FEEDBACK, True) if novel else None
    model = AssociativeChoice()
    optimizer = torch.optim.Adam(model.parameters(), lr=FAMILIAR_RATE)
    for first in range(0, len(familiar), BATCH_SIZE):
        batch = familiar[first:first + BATCH_SIZE]
        update(model, optimizer, encode(batch), torch.from_numpy(batch.target_index))

    inputs = {kind: encode(probe) for kind, probe in probes.items()}
    initial = read_logits(model, inputs)
    novel_scores = [initial["Novel"]]
    if novel:
        optimizer = torch.optim.Adam(model.parameters(), lr=NOVEL_RATE)
        inputs_feedback = encode(feedback)
        targets = torch.from_numpy(feedback.target_index)
        for i in range(N_FEEDBACK):
            update(model, optimizer, inputs_feedback[i:i+1], targets[i:i+1])
            novel_scores.append(read_logits(model, {"Novel": inputs["Novel"]})["Novel"])
    return probes, initial["Familiar"][None], np.stack(novel_scores), model.cue_to_identity.detach().numpy().copy()


@lru_cache(maxsize=1)
def donor_memories():
    memories = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        mapping = np.r_[rng.permutation(FAMILIAR), rng.permutation(NOVEL)]
        matrix = fit_association(seed)[-1]
        memories[seed] = {"cue_to_identity": matrix, "cue_for_object": np.argsort(mapping)}
    return memories


_worker_memories = None


def initialize_memories(memories):
    global _worker_memories
    torch.set_num_threads(1)
    _worker_memories = memories


def frozen_memories():
    return _worker_memories if _worker_memories is not None else donor_memories()

