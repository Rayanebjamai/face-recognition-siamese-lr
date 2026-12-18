"""Cached feature extraction shared by the experiments."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

from . import data
from .config import CONDITIONS, PROCESSED, RESULTS, SEED, cond_name
from .degrade import degrade
from .faces import DEVICE, Detector, Embedder, fill_missing, quality, square_crop
from .status import say


def out_dir(name):
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def load_all():
    say("loading the LFW photo list and the official pairs")
    data.download()
    images = data.image_table()
    pairs = data.load_pairs(images)
    return images, pairs, data.identification_split(images)


def degraded_index(pairs, split, roster):
    """Images that act as a classroom photo somewhere, so need degrading."""
    return np.unique(np.r_[pairs.b, split.probe, roster.idx[roster.role == "probe"]])


def clean_features(images, batch=128):
    """Detect + embed every clean LFW photo once, and measure its quality.
    `*_largest` keeps the result of the progress report's rule (largest face) for comparison."""
    f = PROCESSED / "clean.npz"
    if f.exists():
        say("clean photos were already processed: loading the saved features")
        return dict(np.load(f))
    say(f"processing {len(images)} clean photos: downloading and loading the face models first")
    det, emb, acc = Detector(), Embedder(), {}
    pool, bar = ThreadPoolExecutor(16), Progress("clean photos", len(images))
    for i in range(0, len(images), batch):
        imgs = list(pool.map(data.read_rgb, images.path[i:i + batch]))
        bar.lap("read")
        found = det.detect(imgs)
        bar.lap("detect")
        B, P, ok = det.choose(*found, imgs[0].shape, "central")
        BL, PL, _ = det.choose(*found, imgs[0].shape, "largest")
        B, P = fill_missing(B, P, ok)
        BL, PL = fill_missing(BL, PL, ok)
        e = emb(imgs, B, P)
        el, diff = {k: v.copy() for k, v in e.items()}, np.where(np.abs(B - BL).max(1) > 1)[0]
        if len(diff):
            alt = emb([imgs[j] for j in diff], BL[diff], PL[diff])
            for k in el:
                el[k][diff] = alt[k]
        row = dict(box=B, points=P, found=ok, box_largest=BL, n_faces=np.array([len(x) for x in found[0]]),
                   facenet=e["facenet"], arcface=e["arcface"], facenet_largest=el["facenet"], arcface_largest=el["arcface"],
                   quality=np.array(list(pool.map(quality, imgs, B))),
                   grey=np.stack([cv2.cvtColor(square_crop(im, b, 100), cv2.COLOR_RGB2GRAY) for im, b in zip(imgs, B)]))
        for k, v in row.items():
            acc.setdefault(k, []).append(v)
        bar.lap("embed")
        bar.show(min(i + batch, len(images)))
    out = {k: np.concatenate(v) for k, v in acc.items()}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def finetuned_groups(images, pairs, split, roster, idx):
    """Which fine-tuned model may embed each photo: always one that never saw the person."""
    fold = {p: f"fold{f}" for f, g in pairs.groupby("fold") for p in set(g.person_a) | set(g.person_b)}
    half = {p: f"half{h}" for p, h in zip(split.person, split.half)}
    team = set(roster.person)
    who = images.person.to_numpy()[idx]
    return {"ft_fold": [fold.get(p) for p in who], "ft_half": [half.get(p) for p in who],
            "ft_roster": ["roster" if p in team else None for p in who]}


def degraded_features(images, clean, idx, groups, batch=128):
    """For each condition: features of images `idx`, degraded and then
    (a) e2e   : face detected on the degraded image (centre crop if none found)
    (b) oracle: box and landmarks taken from the clean image.
    The gap between the two is the loss caused by the detector."""
    det = emb = tuned = None
    res, pool = {}, ThreadPoolExecutor(16)
    for c, (kind, level) in enumerate(CONDITIONS, 1):
        name = cond_name(kind, level)
        f = PROCESSED / f"deg_{name}.npz"
        if not f.exists():
            if det is None:
                from .finetune import FineTunedEmbedder
                det, emb = Detector(), Embedder()
                tuned = FineTunedEmbedder(torch.load(PROCESSED / "finetuned.pt"), DEVICE)
            acc, bar = {}, Progress(f"condition {c}/{len(CONDITIONS)} {name}", len(idx), every=15.0)
            for i in range(0, len(idx), batch):
                ids = idx[i:i + batch]
                imgs = list(pool.map(lambda j: degrade(data.read_rgb(images.path[j]), kind, level,
                                                       clean["box"][j], SEED + int(j)), ids))
                bar.lap("read")
                B, P, ok = det(imgs)
                bar.lap("detect")
                Bf, Pf = fill_missing(B, P, ok)
                e, o = emb(imgs, Bf, Pf), emb(imgs, clean["box"][ids], clean["points"][ids])
                row = {"found": ok, "grey": np.stack(
                    [cv2.cvtColor(square_crop(im, b, 100), cv2.COLOR_RGB2GRAY) for im, b in zip(imgs, Bf)])}
                for m in ("facenet", "arcface"):
                    row[f"{m}_e2e"], row[f"{m}_oracle"] = e[m], o[m]
                row.update(tuned([square_crop(im, b, 160) for im, b in zip(imgs, Bf)],
                                 {k: g[i:i + batch] for k, g in groups.items()}))
                for k, v in row.items():
                    acc.setdefault(k, []).append(v)
                bar.lap("embed")
                bar.show(min(i + batch, len(idx)))
            np.savez(f, **{k: np.concatenate(v) for k, v in acc.items()})
        res[name] = f
    return res


class Progress:
    """Prints how far a long loop is and where its time goes."""

    def __init__(self, label, total, every=10.0):
        self.label, self.total, self.every = label, total, every
        self.start = self.mark = time.time()
        self.last = 0.0                                  # so the first batch prints at once
        self.spent = {}

    def lap(self, step):
        now = time.time()
        self.spent[step] = self.spent.get(step, 0) + now - self.mark
        self.mark = now

    def show(self, done):
        now = time.time()
        if now - self.last > self.every or done >= self.total:
            parts = ", ".join(f"{k} {v:.0f}s" for k, v in self.spent.items())
            left = (now - self.start) / done * (self.total - done)
            say(f"{self.label}: {done}/{self.total} images, {now - self.start:.0f}s ({parts}), about {left:.0f}s left")
            self.last = now


def grey_tensor(grey):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.from_numpy(grey).to(dev)[:, None].float() / 255
