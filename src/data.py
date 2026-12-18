"""LFW download, the official pair list and the identification split."""
import csv
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import RAW, SEED
from .status import say

# Public Kaggle copy of LFW (deep-funneled images + the official pair list).
KAGGLE_DATASET = "jessicali9530/lfw-dataset"


def download():
    """Puts data/raw/lfw (one folder per person) and data/raw/pairs.csv in place.
    On Kaggle the photos are copied once to the fast local disk."""
    if (RAW / "lfw").exists() and (RAW / "pairs.csv").exists():
        return
    import kagglehub
    src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    folder = src / "lfw-deepfunneled" / "lfw-deepfunneled"
    if not folder.exists():
        folder = next(src.rglob("Aaron_Eckhart")).parent
    people = sorted(e.name for e in os.scandir(folder) if e.is_dir())
    part, done, t0 = RAW / "lfw_part", 0, time.time()
    say(f"copying the photos of {len(people)} people to the local disk")

    def copy(person):
        (part / person).mkdir(parents=True, exist_ok=True)
        for e in os.scandir(folder / person):
            shutil.copyfile(e.path, part / person / e.name)

    with ThreadPoolExecutor(32) as pool:
        for done, _ in enumerate(pool.map(copy, people), 1):
            if done % 1000 == 0 or done == len(people):
                say(f"copied {done}/{len(people)} people, {time.time() - t0:.0f}s")
    part.rename(RAW / "lfw")
    shutil.copyfile(next(p for p in (src / "pairs.csv", *src.rglob("pairs.csv")) if p.exists()), RAW / "pairs.csv")


def image_table():
    """One row per LFW image: idx, person, num, path (sorted, so stable)."""
    rows = [(p.parent.name, int(p.stem[-4:]), str(p)) for p in sorted((RAW / "lfw").glob("*/*.jpg"))]
    df = pd.DataFrame(rows, columns=["person", "num", "path"])
    df.insert(0, "idx", range(len(df)))
    return df


def load_pairs(images):
    """Official View 2 list: 10 folds of 300 same + 300 different pairs, in order.
    Rows are name,n1,n2 (same person) or name1,n1,name2,n2 (different people)."""
    key = {(p, n): i for i, p, n in zip(images.idx, images.person, images.num)}
    with open(RAW / "pairs.csv", newline="") as f:
        lines = [[c.strip() for c in r if c.strip()] for r in list(csv.reader(f))[1:]]
    lines = [r for r in lines if r]
    per = len(lines) // 20                      # same (= different) pairs per fold
    rows = []
    for j, c in enumerate(lines):
        if len(c) == 3:
            a, b, same = (c[0], int(float(c[1]))), (c[0], int(float(c[2]))), 1
        else:
            a, b, same = (c[0], int(float(c[1]))), (c[2], int(float(c[3]))), 0
        rows.append((j // (2 * per), same, key[a], key[b], a[0], b[0]))
    df = pd.DataFrame(rows, columns=["fold", "same", "a", "b", "person_a", "person_b"])
    assert len(df) == 20 * per and (df.groupby("fold").same.agg(["size", "sum"]) == [2 * per, per]).all().all()
    return df


def check_folds_disjoint(pairs):
    """People never appear in two folds, so training on 9 folds leaks nobody."""
    seen = {}
    for f, g in pairs.groupby("fold"):
        for p in set(g.person_a) | set(g.person_b):
            if seen.setdefault(p, f) != f:
                raise AssertionError(f"{p} is in folds {seen[p]} and {f}")
    return len(seen)


def identification_split(images, seed=SEED):
    """For each person with >= 2 photos: one gallery photo and one probe photo."""
    rng = np.random.default_rng(seed)
    rows = []
    for person, g in images.groupby("person", sort=True):
        if len(g) >= 2:
            a, b = rng.choice(g.idx.to_numpy(), 2, replace=False)
            rows.append((person, a, b))
    df = pd.DataFrame(rows, columns=["person", "gallery", "probe"])
    df["half"] = np.random.default_rng(seed).permutation(len(df)) % 2     # for exp08, part A
    return df


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def roster_split(images, min_photos=10, enrol=5, probe=5, seed=SEED):
    """People with many photos: `enrol` enrolment and `probe` test photos each."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for person, g in images.groupby("person", sort=True):
        if len(g) >= min_photos:
            pick = rng.permutation(g.idx.to_numpy())[:enrol + probe]
            rows += [(person, "enrol" if i < enrol else "probe", i, j) for i, j in enumerate(pick)]
    return pd.DataFrame(rows, columns=["person", "role", "order", "idx"])


def sample_pairs(images, people, n, seed=SEED):
    """n same + n different random pairs using only `people`."""
    rng = np.random.default_rng(seed + 2)
    by = [g.idx.to_numpy() for p, g in images[images.person.isin(people)].groupby("person")]
    multi = [g for g in by if len(g) > 1]
    pos = [rng.choice(multi[rng.integers(len(multi))], 2, replace=False) for _ in range(n)]
    neg = []
    for _ in range(n):
        p, q = rng.choice(len(by), 2, replace=False)
        neg.append((rng.choice(by[p]), rng.choice(by[q])))
    ab = np.array(pos + neg)
    return ab[:, 0], ab[:, 1], np.r_[np.ones(n, int), np.zeros(n, int)]
