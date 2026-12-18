"""Siamese CNNs trained from scratch on LFW crops.

RepoNet  : layer sizes of github.com/adityajn105/Face-Recognition-Siamese-Network
           (Koch et al. style), re-implemented in PyTorch.
SmallNet : batch-normalised alternative with far fewer parameters.
Both end in a logistic unit on |f(x1) - f(x2)| and train with cross-entropy.
"""
import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

from .status import say

SIZE = 100


class RepoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 64, 10), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 7), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 4), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 4), nn.ReLU(), nn.Flatten(),
            nn.Linear(256 * 5 * 5, 4096), nn.Sigmoid())
        self.head = nn.Linear(4096, 1)
        for m in self.modules():                       # initialisation used in the repo
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, 0, 1e-2)
                nn.init.normal_(m.bias, 0.5, 1e-2)
        nn.init.zeros_(self.f[0].bias)
        nn.init.xavier_uniform_(self.head.weight)

    def forward(self, a, b):
        z = self.f(torch.cat([a, b]))
        za, zb = z.chunk(2)
        return self.head((za - zb).abs()).squeeze(1)


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.MaxPool2d(2))


class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 256))
        self.head = nn.Linear(256, 1)

    forward = RepoNet.forward


NETS = {"repo": (RepoNet, 6e-5), "small": (SmallNet, 1e-3)}     # (class, Adam learning rate)


class PairSampler:
    """Balanced random pairs: even positions same person, odd positions different people."""

    def __init__(self, person, allowed, rng):
        self.rng = rng
        code = {p: i for i, p in enumerate(allowed)}
        own = np.array([code.get(p, -1) for p in person])
        self.idx = np.argsort(own, kind="stable")[(own < 0).sum():]
        self.count = np.bincount(own[own >= 0], minlength=len(allowed))
        self.start = np.r_[0, np.cumsum(self.count)[:-1]]
        self.multi = np.where(self.count > 1)[0]

    def __call__(self, n, rng=None):
        r, h = rng or self.rng, n // 2
        p = self.multi[r.integers(len(self.multi), size=h)]
        i, j = r.integers(self.count[p]), r.integers(self.count[p] - 1)
        j += j >= i                                              # two different photos
        q1 = r.integers(len(self.count), size=h)
        q2 = r.integers(len(self.count) - 1, size=h)
        q2 += q2 >= q1                                           # two different people
        a = np.r_[self.start[p] + i, self.start[q1] + r.integers(self.count[q1])]
        b = np.r_[self.start[p] + j, self.start[q2] + r.integers(self.count[q2])]
        return self.idx[a], self.idx[b], np.r_[np.ones(h), np.zeros(h)].astype(np.float32)


def augment(x, rng):
    """Random mirror per photo and a small shift per batch."""
    flip = torch.as_tensor(rng.random(len(x)) < 0.5, device=x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    dx, dy = rng.integers(-5, 6, size=2).tolist()
    return torch.roll(x, (dy, dx), (2, 3))


def _amp(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def predict(net, crops, a, b, bs=512):
    net.eval()
    out = []
    for i in range(0, len(a), bs):
        with _amp(crops.device):
            z = net(crops[a[i:i + bs]], crops[b[i:i + bs]])
        out.append(torch.sigmoid(z.float()).cpu())
    return torch.cat(out).numpy()


_init_lock = threading.Lock()


def build(kind, device, seed):
    """Seeded weights, also when two folds train in parallel threads."""
    with _init_lock:
        torch.default_generator.manual_seed(seed)
        net = NETS[kind][0]()
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.default_generators[device.index].manual_seed(seed)      # dropout
    return net.to(device)


def train(kind, crops, person, allowed, val, steps, batch, seed, every=250):
    """crops: (N,1,100,100) tensor in [0,1]. val = (a, b, same). Keeps the best step."""
    rng, dev = np.random.default_rng(seed), crops.device
    net = build(kind, dev, seed)
    opt = torch.optim.Adam(net.parameters(), NETS[kind][1], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    sampler, loss_fn = PairSampler(person, allowed, rng), nn.BCEWithLogitsLoss()
    best, state, log, run = np.inf, None, [], torch.zeros((), device=dev)
    for step in range(1, steps + 1):
        net.train()
        a, b, y = sampler(batch)
        with _amp(dev):
            z = net(augment(crops[a], rng), augment(crops[b], rng))
        loss = loss_fn(z.float(), torch.as_tensor(y, device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run += loss.detach()
        if step % every == 0:
            p = np.clip(predict(net, crops, val[0], val[1]), 1e-6, 1 - 1e-6)
            vl = float(-(val[2] * np.log(p) + (1 - val[2]) * np.log(1 - p)).mean())
            log.append(dict(step=step, train_loss=float(run) / every, val_loss=vl,
                            val_acc=float(((p >= 0.5) == val[2]).mean())))
            run.zero_()
            say(f"  {kind} network, fold {seed}: step {step}/{steps}, training loss {log[-1]['train_loss']:.3f}, "
                f"validation accuracy {log[-1]['val_acc']:.3f}")
            if vl < best:
                best, state = vl, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net, log


def cross_validate(kind, grey, person, pairs, steps, batch, every=250):
    """Ten folds; with two GPUs, two folds train at the same time.
    Fold f is the test set and fold f+1 the validation set that picks the best step."""
    gpus = torch.cuda.device_count()
    devices = [torch.device("cuda", i) for i in range(gpus)] or [torch.device("cpu")]
    crops = [torch.from_numpy(grey).to(d)[:, None].float() / 255 for d in devices]
    a, b, same, fold = (pairs[c].to_numpy() for c in ("a", "b", "same", "fold"))
    people = {f: set(g.person_a) | set(g.person_b) for f, g in pairs.groupby("fold")}
    prob, logs, models, t0 = np.zeros(len(pairs)), [], {}, time.time()

    def worker(w):
        for f in range(w, 10, len(devices)):
            v = (f + 1) % 10
            allowed = sorted(set(person) - people[f] - people[v])
            te, va = fold == f, fold == v
            net, log = train(kind, crops[w], person, allowed, (a[va], b[va], same[va]), steps, batch, f, every)
            prob[te] = predict(net, crops[w], a[te], b[te])
            logs.extend(dict(net=kind, fold=f, **r) for r in log)
            models[f] = {k: t.cpu() for k, t in net.state_dict().items()}
            acc, took = ((prob[te] >= .5) == same[te]).mean(), time.time() - t0
            say(f"{kind} network, fold {f} DONE: test accuracy {acc:.3f} ({len(models)}/10 folds, "
                  f"{took:.0f}s, about {took / len(models) * (10 - len(models)):.0f}s left)")

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
    return prob, sorted(logs, key=lambda r: (r["fold"], r["step"])), {f: models[f] for f in range(10)}
