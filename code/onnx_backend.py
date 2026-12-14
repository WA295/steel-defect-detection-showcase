#!/usr/bin/env python3
"""ultralytics.YOLO 的最小 ONNX Runtime 替身（只为无 torch 环境下跑 app.py 演示）。

对外接口只实现 app.py 用到的部分：
    yolo = YOLO(onnx_path)
    res  = yolo.predict(source, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    res.orig_img            # 原始 BGR 图
    res.boxes.xyxy / .conf / .cls   # 三个张量式对象，支持 .cpu().numpy()
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort


class _T:
    """模仿 torch.Tensor 的 .cpu().numpy() 链式调用。"""

    def __init__(self, a):
        self._a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def __len__(self):
        return len(self._a)


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T(cls)

    def __len__(self):
        return len(self.conf._a)


class _Result:
    def __init__(self, orig_img, xyxy, conf, cls):
        self.orig_img = orig_img
        self.boxes = _Boxes(xyxy, conf, cls)


def _letterbox(img, new=640, color=114):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (new - nh) // 2, (new - nw) // 2
    out = np.full((new, new, 3), color, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


class YOLO:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4          # 对齐报告里的 4 线程测试口径
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.names = None

    def predict(self, source, imgsz=640, conf=0.25, device="cpu", verbose=False, **_):
        if isinstance(source, (str, bytes)):
            img = cv2.imread(str(source))
            if img is None:
                import imageio.v3 as iio
                img = iio.imread(str(source))[:, :, ::-1]
        else:
            img = source
        img = np.ascontiguousarray(img)
        lb, r, dx, dy = _letterbox(img, imgsz)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]  # (4+nc, 8400)
        pred = out.T
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        cf = scores.max(1)
        m = cf > conf
        pred, cls, cf = pred[m], cls[m], cf[m]
        if len(pred) == 0:
            e = np.zeros((0, 4), np.float32)
            return [_Result(img, e, e[:, 0], e[:, 0].astype(int))]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        keep = []
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            sel = cv2.dnn.NMSBoxes(boxes[idx].tolist(), cf[idx].tolist(), 0.0, 0.45)
            if len(sel):
                keep.extend(idx[np.array(sel).flatten()].tolist())
        keep = np.array(sorted(keep), int)
        b = boxes[keep]
        x1 = (b[:, 0] - dx) / r
        y1 = (b[:, 1] - dy) / r
        x2 = (b[:, 0] + b[:, 2] - dx) / r
        y2 = (b[:, 1] + b[:, 3] - dy) / r
        h, w = img.shape[:2]
        xyxy = np.stack([np.clip(x1, 0, w), np.clip(y1, 0, h),
                         np.clip(x2, 0, w), np.clip(y2, 0, h)], 1).astype(np.float32)
        return [_Result(img, xyxy, cf[keep].astype(np.float32), cls[keep].astype(np.float32))]
