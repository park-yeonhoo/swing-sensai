"""3D body joints at address from one side-view clip, for the side camera's angle (camera.side_yaw).

NLF-L (Sarandi & Pons-Moll, NeurIPS'24), TorchScript nlf_l_multi_0.3.2.patch1 from
github.com/isarandi/nlf releases, under models/nlf/. The SMPL body model is baked into the
TorchScript; no SMPL files are read. We use the nonparametric outputs (24 SMPL joints + 1024
surface points read straight off the localizer field), not the SMPL fit. Its weights are for
non-commercial research use.

Why NLF is not called through its own entry points: the multiperson wrapper runs warping in
float16, which segfaults on CPU in this torch build, and casts to float64, which MPS does not have.
So the crop is rebuilt here exactly the way the wrapper's _get_crops does it (virtual camera rotated
to look at the box centre, box fills the 384 px crop, gamma 0.8 test-time setting), and only the
crop model runs on the accelerator. A mirrored second pass (the wrapper's flip augmentation) is
averaged in. Focal length: the wrapper's default 55 deg on the long side.

Joints are mapped to the H36M-17 layout in camera axes (x right, y down, z away).
"""

from __future__ import annotations

import json

import cv2
import numpy as np

from .paths import NLF_PATH
from .videos import frames, probe

# H36M-17
PELVIS, RHIP, RKNEE, RANK, LHIP, LKNEE, LANK, SPINE, THORAX, NOSE, HEAD = range(11)
LSHO, LELB, LWRI, RSHO, RELB, RWRI = range(11, 17)

# SMPL-24 joint order
S_PELVIS, S_LHIP, S_RHIP, S_LKNEE, S_RKNEE, S_LANK, S_RANK = 0, 1, 2, 4, 5, 7, 8
S_HEAD, S_LSHO, S_RSHO, S_LELB, S_RELB, S_LWRI, S_RWRI = 15, 16, 17, 18, 19, 20, 21



def events(video) -> dict[str, int]:
    return {k: e["frame"] for k, e in
            json.loads((video.out / "events.json").read_text())["events"].items() if e}


def iter_window(video, a: int, b: int):
    for i, f in enumerate(frames(video.path)):
        if i >= b:
            break
        if i >= a:
            yield i, f


# ---------------------------------------------------------------- NLF

def _intrinsics(W: int, H: int, fov_deg: float) -> np.ndarray:
    f = max(W, H) / (2 * np.tan(np.radians(fov_deg) / 2))
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])


def _lookat(fwd: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = fwd / np.linalg.norm(fwd)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])  # rows: new axes in camera coords


def _crop_geometry(K: np.ndarray, box_xyxy, res: int):
    """Rotation R (p_new = R p_cam) and crop intrinsics, as in NLF's
    _get_new_rotation_and_scale with no distortion and up = -y."""
    x0, y0, x1, y1 = box_xyxy
    w, h = x1 - x0, y1 - y0
    pts = np.array([[x0 + w / 2, y0 + h / 2], [x0 + w / 2, y0], [x1, y0 + h / 2],
                    [x0 + w / 2, y1], [x0, y0 + h / 2]])
    cam = (np.linalg.inv(K) @ np.c_[pts, np.ones(5)].T).T
    R = _lookat(cam[0], np.array([0.0, -1.0, 0.0]))
    side = (K @ R @ cam[1:].T).T
    side = side[:, :2] / side[:, 2:]
    size = max(np.linalg.norm(side[0] - side[2]), np.linalg.norm(side[1] - side[3]))
    s = res / size
    Kn = np.array([[K[0, 0] * s, 0, res / 2], [0, K[1, 1] * s, res / 2], [0, 0, 1]])
    return R, Kn, s


class NLF:
    def __init__(self, device: str | None = None):
        import torch
        import torchvision  # noqa: F401  registers the ops the TorchScript file refers to

        device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

        self.torch, self.device = torch, device
        self.m = torch.jit.load(str(NLF_PATH), map_location=device).eval()
        self.res = int(self.m.crop_model.input_resolution)
        cano = self.m.cano_all["smpl"]  # 1024 surface points + 24 joints, metres, y up
        with torch.inference_mode():
            self.w = self.m.get_weights_for_canonical_points(cano)
        # Head top: highest surface point above the head joint. Not the global
        # highest point: the canonical pose has the arms raised above the head.
        c = cano.cpu().numpy()
        V, head = c[:1024], c[1024 + S_HEAD]
        near = np.flatnonzero((np.abs(V[:, 0] - head[0]) < 0.06) & (np.abs(V[:, 2] - head[2]) < 0.12))
        self.head_top = int(near[np.argmax(V[near, 1])])
        self.flip = np.diag([-1.0, 1.0, 1.0])

    def crops(self, img_lin: np.ndarray, K, box, flip: bool):
        R, Kn, s = _crop_geometry(K, box, self.res)
        if flip:
            R = self.flip @ R
        Hm = Kn @ R @ np.linalg.inv(K)
        src = img_lin
        if s < 1:  # pre-blur against aliasing, like the wrapper's pyramid warp
            src = cv2.GaussianBlur(img_lin, (0, 0), 0.5 / s)
        crop = cv2.warpPerspective(src, Hm, (self.res, self.res), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return np.clip(crop, 0, 1) ** (0.8 / 2.2), R, Kn

    def predict(self, rgb_list, K, boxes) -> tuple[np.ndarray, np.ndarray]:
        """(N, 1048, 3) camera-space mm and (N, 1048) uncertainty, flip-averaged."""
        torch = self.torch
        outs, uncs = [], []
        for flip in (False, True):
            cs, Rs, Ks = [], [], []
            for rgb, box in zip(rgb_list, boxes, strict=True):
                lin = (rgb.astype(np.float32) / 255) ** 2.2
                c, R, Kn = self.crops(lin, K, box, flip)
                cs.append(c.transpose(2, 0, 1))
                Rs.append(R)
                Ks.append(Kn)
            x = torch.from_numpy(np.stack(cs)).to(self.device, torch.float16)
            k = torch.from_numpy(np.stack(Ks).astype(np.float32)).to(self.device)
            fl = torch.full((len(cs),), flip, dtype=torch.bool, device=self.device)
            with torch.inference_mode():
                p, u = self.m.crop_model.predict_multi_same_weights(x, k, self.w, fl)
            p = p.float().cpu().numpy().astype(np.float64)
            outs.append(np.einsum("nja,nab->njb", p, np.stack(Rs)))  # row-vector p_new @ R
            uncs.append(u.float().cpu().numpy())
        return (outs[0] + outs[1]) / 2, (uncs[0] + uncs[1]) / 2


def run_nlf(video, model: NLF, a: int, b: int, fov: float = 55.0, batch: int = 8) -> dict:
    """NLF joints for frames a..b-1 of the clip."""
    info = probe(video.path)
    K = _intrinsics(info["width"], info["height"], fov)
    boxes = json.loads((video.out / "boxes.json").read_text())["boxes"]
    P, U, buf = [], [], []

    def flush():
        p, u = model.predict([f for _, f in buf], K, [boxes[i] for i, _ in buf])
        P.append(p)
        U.append(u)
        buf.clear()

    for i, f in iter_window(video, a, b):
        buf.append((i, f.copy()))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    P, U = np.concatenate(P), np.concatenate(U)
    J = P[:, 1024:]
    X = np.zeros((len(P), 17, 3))
    for h, s in [(RHIP, S_RHIP), (RKNEE, S_RKNEE), (RANK, S_RANK), (LHIP, S_LHIP),
                 (LKNEE, S_LKNEE), (LANK, S_LANK), (LSHO, S_LSHO), (LELB, S_LELB),
                 (LWRI, S_LWRI), (RSHO, S_RSHO), (RELB, S_RELB), (RWRI, S_RWRI),
                 (NOSE, S_HEAD)]:
        X[:, h] = J[:, s]
    X[:, HEAD] = P[:, model.head_top]
    X[:, PELVIS] = (X[:, LHIP] + X[:, RHIP]) / 2
    X[:, THORAX] = (X[:, LSHO] + X[:, RSHO]) / 2
    X[:, SPINE] = (X[:, PELVIS] + X[:, THORAX]) / 2
    uv = np.einsum("ab,njb->nja", K, X)
    return {"X_raw": X, "uv": uv[..., :2] / uv[..., 2:], "unc": U[:, 1024:],
            "window": np.array([a, b]), "K": K, "smpl_pelvis": J[:, S_PELVIS]}


# ---------------------------------------------------------------- address only

ADDRESS_FRAMES = 12  # frames before P1 averaged with it (the golfer is still)


def address_nlf(video, model: NLF | None = None) -> np.ndarray:
    """NLF joints (H36M-17, camera axes, mm) over the still frames up to P1, cached per P1.

    Only the few address frames are run, so this is cheap enough for every side-view upload."""
    ev = events(video)
    a, b = max(0, ev["P1"] - ADDRESS_FRAMES), ev["P1"] + 1
    cache = video.out / "nlf_address.npz"
    if cache.exists():
        z = np.load(cache)
        if tuple(z["window"]) == (a, b):
            return z["X_raw"]
    raw = run_nlf(video, model or NLF(), a, b)
    np.savez(cache, X_raw=raw["X_raw"], window=np.array([a, b]))
    return raw["X_raw"]


def body_ratios(X: np.ndarray) -> dict[str, float]:
    """3D shoulder, hip and ankle width over hip-to-ankle leg length, medians over the frames."""
    leg = np.median([np.linalg.norm(F[h] - F[k]) for F in X for h, k in ((LHIP, LANK), (RHIP, RANK))])
    pairs = {"shoulder": (LSHO, RSHO), "hip": (LHIP, RHIP), "ankle": (LANK, RANK)}
    return {j: float(np.median([np.linalg.norm(F[l] - F[r]) for F in X]) / leg) for j, (l, r) in pairs.items()}
