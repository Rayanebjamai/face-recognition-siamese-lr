import numpy as np
from src import degrade as D, metrics as M, pair_lr as L
from src.config import DEGRADATIONS

rng = np.random.default_rng(0)
IMG = np.clip(rng.normal(130, 50, (250, 250, 3)), 0, 255).astype(np.uint8)
IMG = __import__("cv2").GaussianBlur(IMG, (0, 0), 1.0)
BOX = np.array([70, 60, 180, 190.])


def test_degradations_reproducible_and_monotone():
    for k, levels in DEGRADATIONS.items():
        err = []
        for v in levels:
            a, b = D.degrade(IMG, k, v, BOX, 3), D.degrade(IMG, k, v, BOX, 3)
            assert (a == b).all() and a.dtype == np.uint8 and a.shape == IMG.shape
            err.append(((a.astype(float) - IMG) ** 2).mean())
        assert all(x < y for x, y in zip(err, err[1:])), (k, err)


def test_occlusion_area():
    for v in DEGRADATIONS["occlusion"]:
        o = D.degrade(np.full_like(IMG, 9), "occlusion", v, BOX, 1)
        assert abs((o == 0).all(2).sum() / (110 * 130) - v) < 0.01


def test_threshold_matches_brute_force():
    for _ in range(30):
        s, y = rng.normal(size=40).round(1), rng.integers(0, 2, 40)
        t = M.best_threshold(s, y)
        brute = max(((s >= c) == y).mean() for c in np.r_[s, s.max() + 1])
        assert np.isclose(((s >= t) == y).mean(), brute)


def test_tar_at_far():
    neg, pos = np.arange(100) / 100, np.array([0.5, 0.985, 0.995, 2])
    s, y = np.r_[neg, pos], np.r_[np.zeros(100, int), np.ones(4, int)]
    assert M.tar_at_far(s, y, 0.01) == 0.75      # one false accept allowed
    assert M.tar_at_far(s, y, 0.0) == 0.5


def test_phi_symmetric_and_linear_form():
    a, b = rng.normal(size=(60, 16)), rng.normal(size=(60, 16))
    y, g = rng.integers(0, 2, 60), np.arange(60) % 6
    for k in L.FEATURES:
        assert np.allclose(L.phi(a, b, k), L.phi(b, a, k))
        m, _, _ = L.fit(L.phi(a, b, k), y, g, grid=[0.01, 1])
        S = L.score_matrix(m, a, b, k)
        assert np.allclose(np.diag(S), m.decision_function(L.phi(a, b, k)), atol=1e-3)


def test_arc_align_recovers_template():
    from src.faces import ARC_TEMPLATE, arc_align
    img = np.zeros((250, 250, 3), np.uint8)
    th, k = 0.3, 1.7
    R = k * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = ARC_TEMPLATE @ R.T + [60, 20]
    for x, y in pts.round().astype(int):
        img[y - 2:y + 3, x - 2:x + 3] = 255
    out = arc_align(img, pts)
    for x, y in ARC_TEMPLATE.round().astype(int):
        assert out[y, x, 0] > 100


def test_batched_crops_match_area_resize():
    import torch
    from src.fast_mtcnn import area_crops
    x = torch.as_tensor(np.stack([IMG, IMG[::-1].copy()]))
    integral = torch.zeros(2, 251, 251, 3, dtype=torch.float64)
    integral[:, 1:, 1:] = x.double().cumsum(1).cumsum(2)
    boxes = torch.tensor([[10.5, 20.2, 90.7, 130.9], [-8, -5, 13, 17], [200, 190, 270, 300], [5, 5, 12, 16.]])
    inds = torch.tensor([0, 1, 0, 1])
    crops, ok = area_crops(integral, inds, boxes, 24, 250, 250)
    assert ok.all()
    for c, k, (x1, y1, x2, y2) in zip(crops, inds, boxes.trunc().int().tolist()):
        x1, y1, x2, y2 = max(x1, 1) - 1, max(y1, 1) - 1, min(x2, 250), min(y2, 250)
        ref = torch.nn.functional.interpolate(x[k].permute(2, 0, 1)[None, :, y1:y2, x1:x2].float(), size=(24, 24), mode="area")
        assert torch.allclose(c, ref[0], atol=1e-3)


def test_pair_sampler():
    from src.siamese_cnn import PairSampler
    person = np.array(list("aabbbcddeeeef"))
    s = PairSampler(person, ["a", "b", "c", "e"], np.random.default_rng(0))
    a, b, y = s(4000)
    assert set(person[a]) | set(person[b]) == set("abce")
    assert ((person[a] == person[b]) == (y == 1)).all() and (a != b).all() and y.mean() == 0.5
