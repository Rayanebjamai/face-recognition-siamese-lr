"""Six reproducible degradations applied to a uint8 RGB image."""
import cv2
import numpy as np


def degrade(img, kind, level, box=None, seed=0):
    """box = face box (x1, y1, x2, y2) on the CLEAN image; only occlusion uses it."""
    h, w = img.shape[:2]
    if kind == "clean":
        return img.copy()
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), level)
    if kind == "lowres":
        small = cv2.resize(img, (max(1, round(w * level)), max(1, round(h * level))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
    if kind == "dark":
        lut = (255 * (np.arange(256) / 255.0) ** level).round().astype(np.uint8)
        return cv2.LUT(img, lut)
    rng = np.random.default_rng([seed, 7])   # same side / position at every level
    if kind == "shadow":
        ramp = np.linspace(1.0, 1.0 - level, w, dtype=np.float32)
        if rng.random() < 0.5:
            ramp = ramp[::-1]
        return (img * ramp[None, :, None]).round().astype(np.uint8)
    if kind == "occlusion":
        x1, y1, x2, y2 = np.clip(np.round(box), 0, [w, h, w, h]).astype(int)
        bw, bh = x2 - x1, y2 - y1
        ow, oh = round(bw * level ** 0.5), round(bh * level ** 0.5)
        u, v = rng.random(2)
        ox, oy = x1 + round(u * (bw - ow)), y1 + round(v * (bh - oh))
        out = img.copy()
        out[oy:oy + oh, ox:ox + ow] = 0
        return out
    raise ValueError(kind)
