"""Fine-tuning the pretrained FaceNet as a Siamese network with a logistic-regression output.

    photo 1 -> [ frozen layers ] -> [ fine-tuned layers ] -> embedding a \\
                                       (same weights)                      -> w.[|a-b|, a*b] + b -> P(same)
    photo 2 -> [ frozen layers ] -> [ fine-tuned layers ] -> embedding b /

The output starts as a plain cosine score, so step 0 is the frozen baseline.
The frozen layers never change, so their output is computed once and kept on the GPU.
"""
import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from facenet_pytorch import InceptionResnetV1

from . import data
from .config import CONDITIONS, SEED
from .degrade import degrade
from .faces import legacy_weights, square_crop
from .status import say

# How much of FaceNet is unfrozen (the rest keeps its pretrained weights).
DEPTHS = {"embedding layer": ["last_linear", "last_bn"],
          "+ last 6 blocks": ["repeat_3", "block8", "last_linear", "last_bn"],
          "+ reduction block": ["mixed_7a", "repeat_3", "block8", "last_linear", "last_bn"]}
RATES = [1e-5, 1e-4, 1e-3]
LOWER = ["conv2d_1a", "conv2d_2a", "conv2d_2b", "maxpool_3a", "conv2d_3b", "conv2d_4a", "conv2d_4b",
         "repeat_1", "mixed_6a", "repeat_2"]
UPPER = ["mixed_7a", "repeat_3", "block8", "avgpool_1a", "last_linear", "last_bn"]


def devices():
    return [torch.device("cuda", i) for i in range(torch.cuda.device_count())] or [torch.device("cpu")]


def amp(dev):
    return torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda")


def load_facenet():
    with legacy_weights():
        return InceptionResnetV1(pretrained="vggface2").eval()


class Lower(nn.Module):
    """Layers that stay frozen in every configuration."""

    def __init__(self, net):
        super().__init__()
        self.f = nn.Sequential(*[getattr(net, n) for n in LOWER])

    @torch.no_grad()
    def forward(self, crops):                              # list of 160x160 uint8 crops
        dev = next(self.parameters()).device
        x = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float()
        with amp(dev):
            return self.f((x - 127.5) / 128).half() if dev.type == "cuda" else self.f((x - 127.5) / 128)


class Siamese(nn.Module):
    """Trainable top of FaceNet plus the logistic-regression output."""

    def __init__(self, net, scale=12.0, bias=-5.0):
        super().__init__()
        for n in UPPER:
            setattr(self, n, copy.deepcopy(getattr(net, n)))
        self.head = nn.Linear(1024, 1)
        with torch.no_grad():                              # start: logit = scale * cosine + bias
            self.head.weight.zero_()
            self.head.weight[0, 512:] = scale
            self.head.bias.fill_(bias)

    def embed(self, z):
        for n in UPPER[:-2]:
            z = getattr(self, n)(z)
        z = self.last_bn(self.last_linear(z.flatten(1)))
        return nn.functional.normalize(z.float(), dim=1)

    def forward(self, za, zb):
        a, b = self.embed(torch.cat([za, zb])).chunk(2)
        with torch.autocast(a.device.type, enabled=False):         # full precision for the score
            return self.head(torch.cat([(a - b).abs(), a * b], 1)).squeeze(1)


def build_bank(images, box, views=4, batch=128):
    """Frozen-layer output of every photo in 4 versions: clean, mirrored, and two with a
    random classroom degradation. Returns {view: tensor} on each GPU."""
    devs, net, pool = devices(), load_facenet(), ThreadPoolExecutor(16)
    lower = Lower(net).to(devs[0]).eval()
    pick = np.random.default_rng(SEED + 5).integers(1, len(CONDITIONS), size=(views, len(images)))
    bank, t0 = None, time.time()
    for v in range(views):
        def crop(j):
            im = data.read_rgb(images.path[j])
            if v >= 2:
                im = degrade(im, *CONDITIONS[pick[v, j]], box[j], SEED + 1000 * v + int(j))
            c = square_crop(im, box[j], 160)
            return c[:, ::-1].copy() if v % 2 else c
        for i in range(0, len(images), batch):
            z = lower(list(pool.map(crop, range(i, min(i + batch, len(images))))))
            if bank is None:                               # about 6 GB for all of LFW
                bank = torch.empty((views, len(images), *z.shape[1:]), dtype=z.dtype, device=devs[0])
            bank[v, i:i + len(z)] = z
        say(f"frozen-layer features: version {v + 1}/{views} of {len(images)} photos ready, {time.time() - t0:.0f}s")
    return [bank if d == devs[0] else bank.to(d) for d in devs]


@torch.no_grad()
def pair_logits(model, bank, a, b, view_b=0, bs=512):
    dev, out = bank.device, []
    view_b = np.broadcast_to(view_b, len(a))
    for i in range(0, len(a), bs):
        s = slice(i, i + bs)
        with amp(dev):
            out.append(model(bank[0, a[s]], bank[view_b[s], b[s]]).float().cpu())
    return torch.cat(out).numpy()


def log_loss(logit, y):
    return float(np.mean(np.logaddexp(0, -logit) * y + np.logaddexp(0, logit) * (1 - y)))


def finetune(net, bank, sampler, val, depth, lr, steps, seed, batch=128, every=50, degraded=True, decay=1e-4):
    """Trains one Siamese model; keeps the step with the lowest validation loss (step 0 = frozen)."""
    dev, rng = bank.device, np.random.default_rng(seed)
    model = Siamese(net).to(dev).eval()                    # eval: batch-norm statistics stay fixed
    for p in model.parameters():
        p.requires_grad_(False)
    body = [p for n in DEPTHS[depth] for p in getattr(model, n).parameters()]
    head = list(model.head.parameters())
    for p in body + head:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=body, lr=lr), dict(params=head, lr=1e-2)], weight_decay=decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    va, vb, vy = val
    both = (np.r_[va, va], np.r_[vb, vb], np.r_[np.zeros(len(va), int), np.full(len(va), 2)]) if degraded else (va, vb, 0)
    vyy = np.r_[vy, vy] if degraded else vy

    def check(step):
        z = pair_logits(model, bank, *both)
        n = len(vy)
        return dict(step=step, val_loss=log_loss(z, vyy), val_acc=float(((z >= 0) == vyy).mean()),
                    val_acc_clean=float(((z[:n] >= 0) == vy).mean()))

    log = [check(0)]
    best, state = log[0]["val_loss"], copy.deepcopy(model.state_dict())
    for step in range(1, steps + 1):
        a, b, y = sampler(batch, rng)
        v = rng.integers(0, 4 if degraded else 2, size=batch)      # version of the second photo
        u = rng.integers(0, 2, size=batch)                         # clean or mirrored first photo
        with amp(dev):
            z = model(bank[u, a], bank[v, b])
        loss = nn.functional.binary_cross_entropy_with_logits(z.float(), torch.as_tensor(y, device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % every == 0:
            log.append(check(step))
            if log[-1]["val_loss"] < best:
                best, state = log[-1]["val_loss"], copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    best_row = min(log, key=lambda r: r["val_loss"])
    return model, log, best_row


def run_jobs(jobs, work, label):
    """Runs jobs on all GPUs at once, printing progress. work(job, gpu_index) -> result."""
    n, t0, results = len(devices()), time.time(), {}

    def worker(w):
        for i in range(w, len(jobs), n):
            results[i] = work(jobs[i], w)
            k, took = len(results), time.time() - t0
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                say(f"{label}: {k}/{len(jobs)} models trained, {took:.0f}s, about {took / k * (len(jobs) - k):.0f}s left")

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(worker, range(n)))
    return [results[i] for i in range(len(jobs))]


@torch.no_grad()
def embed_photos(model, bank, idx, bs=1024):
    """Fine-tuned embeddings of clean photos."""
    out = []
    for i in range(0, len(idx), bs):
        with amp(bank.device):
            out.append(model.embed(bank[0, idx[i:i + bs]]).cpu())
    return torch.cat(out).numpy()


def head_weights(state):
    """Weights and bias of the logistic output, for scoring whole galleries."""
    return state["head.weight"][0].double().numpy(), float(state["head.bias"][0])


class FineTunedEmbedder:
    """Runs the saved fine-tuned models on new crops; each photo uses the model that never saw its person."""

    def __init__(self, states, device):
        net = load_facenet()
        self.lower, self.device = Lower(net).to(device).eval(), device
        self.models = {}
        for k, st in states.items():
            self.models[k] = Siamese(net).to(device).eval()
            self.models[k].load_state_dict(st)

    @torch.no_grad()
    def __call__(self, crops, groups):
        """groups: {name: model key per photo, or None}. Returns {name: embeddings (zeros if None)}."""
        z, res = self.lower(crops), {}
        for name, keys in groups.items():
            out = np.zeros((len(crops), 512), np.float32)
            for k in set(keys) - {None}:
                sel = np.array([x == k for x in keys])
                with amp(self.device):
                    out[sel] = self.models[k].embed(z[torch.as_tensor(sel, device=self.device)]).cpu().numpy()
            res[name] = out
        return res
