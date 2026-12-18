"""One-line start for every experiment notebook."""
import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data, pipeline as P, plots as V
from . import metrics as M
from . import pair_lr as L
from .status import say, watch

NETS = {"facenet": "FaceNet", "arcface": "ArcFace"}


def start(name):
    """Returns the results folder, the LFW tables and the photo features (computed once, then reloaded)."""
    watch()
    say(f"{name}: starting")
    images, pairs, split = P.load_all()
    return P.out_dir(name), images, pairs, split, P.clean_features(images)


def columns(pairs):
    return tuple(pairs[c].to_numpy() for c in ("a", "b", "same", "fold"))
