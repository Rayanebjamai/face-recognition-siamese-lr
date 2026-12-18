"""Batched version of facenet-pytorch's detect_face (same networks, same steps).

The library crops and resizes each candidate box in a Python loop. Here all crops
of a stage are averaged at once from an integral image, which gives the same
"area" resize (checked in tests/test_core.py). On 128 real photos both versions
found the same faces, with boxes and landmarks within 0.0001 px.
"""
import numpy as np
import torch
from facenet_pytorch.models.utils.detect_face import (
    batched_nms, batched_nms_numpy, bbreg, fixed_batch_process, generateBoundingBox, imresample, rerec)


def area_crops(integral, inds, boxes, size, w, h):
    """Area-resized crops (n,3,size,size) and a mask of boxes that are not empty."""
    b = boxes[:, :4].trunc().long()
    x1, y1 = b[:, 0].clamp(min=1) - 1, b[:, 1].clamp(min=1) - 1
    x2, y2 = b[:, 2].clamp(max=w), b[:, 3].clamp(max=h)
    ok = (x2 > x1) & (y2 > y1)
    inds, x1, y1, x2, y2 = inds[ok], x1[ok], y1[ok], x2[ok], y2[ok]
    i = torch.arange(size, device=b.device)[None]

    def edges(lo, hi):                                   # bins of adaptive average pooling
        n = (hi - lo)[:, None]
        return lo[:, None] + i * n // size, lo[:, None] + ((i + 1) * n + size - 1) // size

    (xa, xb), (ya, yb) = edges(x1, x2), edges(y1, y2)
    k = inds[:, None, None]
    at = lambda y, x: integral[k, y[:, :, None], x[:, None, :]]
    total = at(yb, xb) - at(ya, xb) - at(yb, xa) + at(ya, xa)
    area = ((yb - ya)[:, :, None] * (xb - xa)[:, None, :])[..., None]
    return (total / area).permute(0, 3, 1, 2).float(), ok


@torch.no_grad()
def detect_faces(net, imgs, device):
    """imgs: uint8 array (n,h,w,3). Returns per-image arrays of boxes (k,5) and points (k,5,2)."""
    x = torch.as_tensor(imgs, device=device)
    n, h, w = x.shape[:3]
    integral = torch.zeros(n, h + 1, w + 1, 3, dtype=torch.float64, device=device)
    integral[:, 1:, 1:] = x.double().cumsum(1).cumsum(2)
    x = x.permute(0, 3, 1, 2).float()
    norm = lambda t: (t - 127.5) * 0.0078125

    # Stage 1: P-Net on an image pyramid
    scale, side, boxes, inds = 12.0 / net.min_face_size, min(h, w) * 12.0 / net.min_face_size, [], []
    while side >= 12:
        reg, prob = net.pnet(norm(imresample(x, (int(h * scale + 1), int(w * scale + 1)))))
        bx, im = generateBoundingBox(reg, prob[:, 1], scale, net.thresholds[0])
        keep = batched_nms(bx[:, :4], bx[:, 4], im, 0.5)
        boxes.append(bx[keep]); inds.append(im[keep])
        scale, side = scale * net.factor, side * net.factor
    boxes, inds = torch.cat(boxes), torch.cat(inds)
    keep = batched_nms(boxes[:, :4], boxes[:, 4], inds, 0.7)
    boxes, inds = boxes[keep], inds[keep]
    size = (boxes[:, 2:4] - boxes[:, :2]).repeat(1, 2)
    boxes = rerec(torch.cat([boxes[:, :4] + boxes[:, 5:9] * size, boxes[:, 4:5]], 1))
    points = torch.zeros(0, 5, 2, device=device)

    # Stage 2: R-Net
    if len(boxes):
        crops, ok = area_crops(integral, inds, boxes, 24, w, h)
        boxes, inds = boxes[ok], inds[ok]
        reg, prob = fixed_batch_process(norm(crops), net.rnet)
        ok = prob[:, 1] > net.thresholds[1]
        boxes, inds, reg = torch.cat([boxes[ok, :4], prob[ok, 1:]], 1), inds[ok], reg[ok]
        keep = batched_nms(boxes[:, :4], boxes[:, 4], inds, 0.7)
        boxes, inds = rerec(bbreg(boxes[keep], reg[keep])), inds[keep]

    # Stage 3: O-Net with landmarks
    if len(boxes):
        crops, ok = area_crops(integral, inds, boxes, 48, w, h)
        boxes, inds = boxes[ok], inds[ok]
        reg, pts, prob = fixed_batch_process(norm(crops), net.onet)
        ok = prob[:, 1] > net.thresholds[2]
        boxes, inds, reg, pts = torch.cat([boxes[ok, :4], prob[ok, 1:]], 1), inds[ok], reg[ok], pts[ok]
        size = boxes[:, 2:4] - boxes[:, :2] + 1
        points = torch.stack([size[:, :1] * pts[:, :5] + boxes[:, :1] - 1,
                              size[:, 1:] * pts[:, 5:] + boxes[:, 1:2] - 1], 2)
        boxes = bbreg(boxes, reg)
        keep = batched_nms_numpy(boxes[:, :4], boxes[:, 4], inds, 0.7, "Min")
        boxes, inds, points = boxes[keep], inds[keep], points[keep]

    boxes, points, inds = boxes.cpu().numpy(), points.cpu().numpy(), inds.cpu().numpy()
    return [boxes[inds == i] for i in range(n)], [points[inds == i] for i in range(n)]
