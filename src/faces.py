"""Detection, cropping and the two frozen embedding networks."""
import contextlib
import functools
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

from .config import PROCESSED
from .fast_mtcnn import detect_faces

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEVICE2 = torch.device("cuda:1") if torch.cuda.device_count() > 1 else DEVICE
ARC_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ARC_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
CENTER_BOX = np.array([68.0, 62.0, 182.0, 188.0])      # fallback for 250x250 LFW images


@contextlib.contextmanager
def legacy_weights():
    """facenet-pytorch ships its weights in the old pickle format, which recent
    PyTorch only reads with weights_only=False. Limited to loading that package's
    own files, whose code we already run."""
    original = torch.load
    torch.load = functools.partial(original, weights_only=False)
    try:
        yield
    finally:
        torch.load = original


class Detector:
    def __init__(self):
        with legacy_weights():
            self.net = MTCNN(select_largest=True, min_face_size=40, device=DEVICE)

    def __call__(self, imgs, rule="central"):
        """Returns boxes (n,4), landmarks (n,5,2) and found flags (n,).
        largest: biggest box (progress report). central: size minus distance from the photo centre,
        because the labelled person stands in the middle of an LFW photo."""
        boxes, points = self.detect(imgs)
        return self.choose(boxes, points, imgs[0].shape, rule)

    def detect(self, imgs):
        return detect_faces(self.net, np.stack(imgs), DEVICE)

    @staticmethod
    def choose(boxes, points, shape, rule):
        n, (h, w) = len(boxes), shape[:2]
        B, P = np.full((n, 4), np.nan), np.full((n, 5, 2), np.nan)
        for i, b in enumerate(boxes):
            if len(b):
                score = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                if rule == "central":
                    cx, cy = (b[:, 0] + b[:, 2]) / 2 - w / 2, (b[:, 1] + b[:, 3]) / 2 - h / 2
                    score = score - 2 * (cx ** 2 + cy ** 2)
                j = int(np.argmax(score))
                B[i], P[i] = b[j, :4], points[i][j]
        return B, P, ~np.isnan(B[:, 0])


def square_crop(img, box, size):
    """Square box, tight crop, black padding outside the image."""
    x1, y1, x2, y2 = box
    s, cx, cy = max(x2 - x1, y2 - y1), (x1 + x2) / 2, (y1 + y2) / 2
    k = size / s
    M = np.array([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]], np.float32)
    inter = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (size, size), flags=inter)


def arc_align(img, points):
    """Similarity transform of five landmarks onto the 112x112 ArcFace template."""
    src, dst = points.astype(np.float64), ARC_TEMPLATE.astype(np.float64)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / 5)
    d = np.array([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ np.diag(d) @ Vt
    k = (S * d).sum() / a.var(0).sum()
    M = np.hstack([k * R, (md - k * R @ ms)[:, None]])
    return cv2.warpAffine(img, M, (112, 112), flags=cv2.INTER_LINEAR)


def default_points(box):
    """Average landmark positions inside a box, for images with no detection."""
    rel = np.array([[0.31, 0.39], [0.69, 0.39], [0.50, 0.60], [0.35, 0.78], [0.65, 0.78]])
    return box[:2] + rel * (box[2:] - box[:2])


class Embedder:
    """FaceNet-style Inception-ResNet-v1 and ArcFace ResNet-50, both frozen."""

    def __init__(self):
        from onnx2torch import convert
        with legacy_weights():
            self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        onnx = PROCESSED / "w600k_r50.onnx"
        if not onnx.exists():
            z = PROCESSED / "buffalo_l.zip"
            urllib.request.urlretrieve(ARC_URL, z)
            with zipfile.ZipFile(z) as f:
                f.extract("w600k_r50.onnx", PROCESSED)
            z.unlink()
        self.arcface = convert(str(onnx)).eval().to(DEVICE2)
        self.pool = ThreadPoolExecutor(2)

    @torch.no_grad()
    def _run(self, net, device, crops, div, bs=256):
        out = []
        for i in range(0, len(crops), bs):
            x = torch.from_numpy(np.stack(crops[i:i + bs])).to(device).permute(0, 3, 1, 2).float()
            z = net((x - 127.5) / div)
            out.append(torch.nn.functional.normalize(z, dim=1).cpu())
        return torch.cat(out).numpy()

    def __call__(self, imgs, boxes, points):
        fn = [square_crop(im, b, 160) for im, b in zip(imgs, boxes)]
        ar = [arc_align(im, p) for im, p in zip(imgs, points)]
        f = self.pool.submit(self._run, self.facenet, DEVICE, fn, 128.0)     # one network per GPU
        a = self.pool.submit(self._run, self.arcface, DEVICE2, ar, 127.5)
        return {"facenet": f.result(), "arcface": a.result()}


def fill_missing(B, P, found):
    """Centre crop and average landmarks where the detector found nothing."""
    B, P = B.copy(), P.copy()
    for i in np.where(~found)[0]:
        B[i], P[i] = CENTER_BOX, default_points(CENTER_BOX)
    return B, P


def yaw_proxy(points):
    """0 = frontal; grows as the nose moves away from the midpoint of the eyes."""
    eye_l, eye_r, nose = points[:, 0], points[:, 1], points[:, 2]
    axis = eye_r - eye_l
    d2 = (axis ** 2).sum(1)
    return ((nose - (eye_l + eye_r) / 2) * axis).sum(1) / d2


def quality(img, box):
    """Brightness, contrast, sharpness (variance of the Laplacian) and width of the face."""
    g = cv2.cvtColor(square_crop(img, box, 100), cv2.COLOR_RGB2GRAY)
    return [g.mean(), g.std(), cv2.Laplacian(g, cv2.CV_64F).var(), box[2] - box[0]]
