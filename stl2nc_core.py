"""stl2nc core: STL -> height map -> raster toolpath (G-code), plus a simulation of the carved result.

The model is carved from the top, as a 3-axis job (2.5D relief, e.g. a stamp from Stamp 3D Studio).
Output frame: X0 Y0 = lower-left corner (or centre) of the model's footprint, Z0 = top of the model =
top of the stock. Cutting goes to negative Z.

    python stl2nc_core.py stamp.stl stamp.nc --tool 1.0 --feed-cut 300 --step-down 0.3
"""
import argparse
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

# pixels per tool radius, most pixels in the height map
QUALITY = {"fast": (4, 1_000_000), "normal": (7, 2_500_000), "fine": (11, 5_000_000)}
RAPID, TRAVEL, PLUNGE, CUT = 0, 1, 2, 3
EPS = 1e-4
LEFT_TOL = 0.1   # mm above the model that counts as left over (uncut) ...
LEFT_XY = 0.1    # ... and this far sideways from it
OVER_TOL = 0.02  # mm below the model that counts as cut into it (only with a negative allowance)
MIN_DIA = 0.02


@dataclass(frozen=True)
class CamParams:
    tool_dia: float = 1.0          # 엔드밀 지름, mm (V-bit: 몸통 지름, the widest the cone gets)
    tool_type: str = "flat"        # flat | ball | vbit
    v_angle: float = 30.0          # V-bit included angle, degrees
    tip_dia: float = 0.2           # V-bit flat tip diameter, mm
    feed_travel: float = 1000.0    # 이송속도: moves above the stock that do not cut, mm/min
    feed_cut: float = 300.0        # 조각속도: cutting moves, mm/min
    feed_plunge: float = 100.0     # 진입속도: going down into the stock, mm/min
    step_down: float = 0.3         # 1회 조각 깊이, mm
    max_depth: float = 0.0         # 최대 가공 깊이 below the top, mm (0 = whole model height)
    allowance: float = 0.0         # 측면 가공 여유, mm: + leaves stock on the walls, - cuts into them
    stepover: float = 0.4          # distance between passes, fraction of the tool diameter (V-bit: tip)
    safe_z: float = 3.0            # 안전 높이 above the stock top, mm
    spindle: int = 12000           # rpm, 0 = no M3/M5
    direction: str = "x"           # passes along x | y
    origin: str = "lower_left"     # lower_left | center
    quality: str = "normal"        # fast | normal | fine

    @property
    def path_key(self):
        """Fields that change the toolpath (the feeds only change the G-code and the time)."""
        return (self.tool_dia, self.tool_type, self.v_angle, self.tip_dia, self.allowance, self.step_down, self.max_depth, self.stepover,
                self.safe_z, self.direction, self.origin, self.quality)


# ---------------------------------------------------------------- STL

def load_stl(path):
    """Triangles of a binary or ASCII STL as float64 (N, 3, 3)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if 84 + 50 * n == len(data):
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data, rec, n, 84)["v"].astype(np.float64)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not nums:
        raise ValueError("STL 을 읽지 못했습니다 (삼각형이 없음)")
    v = np.array(nums, dtype=np.float64)
    return v[: len(v) // 3 * 3].reshape(-1, 3, 3)


class Model:
    def __init__(self, tris):
        tris = np.asarray(tris, dtype=np.float64)
        if len(tris) == 0:
            raise ValueError("빈 모델입니다")
        self.tris = tris
        pts = tris.reshape(-1, 3)
        self.lo, self.hi = pts.min(axis=0), pts.max(axis=0)
        self.top = float(self.hi[2])
        self.height = float(self.hi[2] - self.lo[2])
        self.size = self.hi - self.lo

    @classmethod
    def load(cls, path):
        return cls(load_stl(path))


# ---------------------------------------------------------------- height map

def heightmap(tris, lo, res, nx, ny):
    """Highest surface over each pixel centre (lo + (i + 0.5) * res); -inf where nothing is.
    Every non-vertical triangle is rasterised; the top surface wins by taking the max, so the
    winding of the STL does not matter. Small triangles go through in batches of equal-size boxes."""
    H = np.full(ny * nx, -np.inf)
    X = (tris[:, :, 0] - lo[0]) / res - 0.5
    Y = (tris[:, :, 1] - lo[1]) / res - 0.5
    Z = tris[:, :, 2]
    d = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    i0 = np.maximum(np.ceil(X.min(1) - 1e-9), 0).astype(np.int64)
    i1 = np.minimum(np.floor(X.max(1) + 1e-9), nx - 1).astype(np.int64)
    j0 = np.maximum(np.ceil(Y.min(1) - 1e-9), 0).astype(np.int64)
    j1 = np.minimum(np.floor(Y.max(1) + 1e-9), ny - 1).astype(np.int64)
    keep = (np.abs(d) > 1e-12) & (i1 >= i0) & (j1 >= j0)
    X, Y, Z, d, i0, i1, j0, j1 = (a[keep] for a in (X, Y, Z, d, i0, i1, j0, j1))
    if not len(d):
        return H.reshape(ny, nx)
    W = 1 << np.ceil(np.log2(i1 - i0 + 1)).astype(np.int64)
    Hh = 1 << np.ceil(np.log2(j1 - j0 + 1)).astype(np.int64)
    e = -1e-7

    def raster(idx, w, h):
        ii = i0[idx, None, None] + np.arange(w)[None, None, :]
        jj = j0[idx, None, None] + np.arange(h)[None, :, None]
        x0, x1, x2 = (X[idx, k, None, None] for k in range(3))
        y0, y1, y2 = (Y[idx, k, None, None] for k in range(3))
        dd = d[idx, None, None]
        l1 = ((ii - x0) * (y2 - y0) - (x2 - x0) * (jj - y0)) / dd
        l2 = ((x1 - x0) * (jj - y0) - (ii - x0) * (y1 - y0)) / dd
        l0 = 1 - l1 - l2
        m = (l0 >= e) & (l1 >= e) & (l2 >= e) & (ii <= i1[idx, None, None]) & (jj <= j1[idx, None, None])
        z = l0 * Z[idx, 0, None, None] + l1 * Z[idx, 1, None, None] + l2 * Z[idx, 2, None, None]
        np.maximum.at(H, (jj * nx + ii)[m], z[m])

    big = W * Hh > 4096
    for k in np.flatnonzero(big):
        raster(np.array([k]), int(i1[k] - i0[k] + 1), int(j1[k] - j0[k] + 1))
    small = np.flatnonzero(~big)
    key = W[small] * 8192 + Hh[small]
    for kv in np.unique(key):
        idx = small[key == kv]
        w, h = int(kv // 8192), int(kv % 8192)
        step = max(1, 2_000_000 // (w * h))
        for s in range(0, len(idx), step):
            raster(idx[s:s + step], w, h)
    return H.reshape(ny, nx)


def auto_depth(model):
    """Depth that carves the relief but keeps the plate: top minus the lowest surface seen from
    above inside the footprint. A model with no plate (just the design) gets its full height."""
    res = max(float(model.size[:2].max()) / 300, 1e-3)
    nx, ny = (max(1, math.ceil(model.size[k] / res)) for k in (0, 1))
    H = heightmap(model.tris, model.lo, res, nx, ny)
    seen = H[np.isfinite(H)]
    if not len(seen):
        return model.height
    depth = model.top - float(seen.min())
    return depth if depth > 0.05 else model.height


# ---------------------------------------------------------------- tool shape and morphology

@dataclass
class Kernel:
    rf: float          # tool radius in pixels
    rpx: int
    flat: bool
    dy: np.ndarray
    dx: np.ndarray
    prof: np.ndarray   # height of the tool's surface above its tip at that offset, mm


def tool_reach(p, depth):
    """Widest radius of the tool that can touch the stock when the tip is `depth` deep. A V-bit's
    cone only gets wide high up: beyond this radius it is above the stock top."""
    R = p.tool_dia / 2
    if p.tool_type != "vbit":
        return R
    return min(R, p.tip_dia / 2 + depth * math.tan(math.radians(p.v_angle) / 2))


def profile(p, d):
    """Height of the tool's surface above its tip at distance d (mm) from its axis."""
    R = p.tool_dia / 2
    if p.tool_type == "ball":
        return R - np.sqrt(np.maximum(R * R - d * d, 0))
    if p.tool_type == "vbit":
        return np.maximum(d - p.tip_dia / 2, 0) / math.tan(math.radians(p.v_angle) / 2)
    return np.zeros_like(d)


def disk_kernel(radius, res):
    return _kernel(radius / res, res, True, lambda d: np.zeros_like(d))


def tool_kernel(p, res, depth, grow=0.0):
    """The tool as offsets and heights. grow (= side allowance) widens it sideways: the profile
    starts `grow` further out (or further in when negative)."""
    reach = max(tool_reach(p, depth) + grow, MIN_DIA / 2)
    return _kernel(reach / res, res, p.tool_type == "flat", lambda d: profile(p, np.maximum(d - grow, 0)))


def _kernel(rf, res, flat, prof_fn):
    rpx = int(math.floor(rf + 1e-9))
    oy, ox = np.mgrid[-rpx:rpx + 1, -rpx:rpx + 1]
    m = ox * ox + oy * oy <= rf * rf + 1e-9
    return Kernel(rf, rpx, flat, oy[m], ox[m], prof_fn(np.hypot(ox[m], oy[m]) * res))


def run_max(a, L):
    """out[:, i] = max(a[:, i:i + L]) by doubling windows: log(L) passes instead of L."""
    m, k = a, 1
    while 2 * k <= L:
        m = np.maximum(m[:, :-k], m[:, k:])
        k *= 2
    n = a.shape[1] - L + 1
    return np.maximum(m[:, :n], m[:, L - k:L - k + n])


def dilate(a, kern, fill):
    """out[q] = max over the tool's offsets o of a[q + o] - prof(o).
    With a = target height this is the lowest tip height that does not cut into it (cutter location)."""
    ny, nx = a.shape
    r = kern.rpx
    ap = np.pad(a, r, constant_values=fill)
    out = np.full_like(a, -np.inf)
    if kern.flat:  # disk = rows of runs: one window max per row
        for oy in range(-r, r + 1):
            w = int(math.floor(math.sqrt(max(kern.rf * kern.rf - oy * oy, 0)) + 1e-9))
            slab = ap[r + oy:r + oy + ny, r - w:r + w + nx]
            np.maximum(out, run_max(slab, 2 * w + 1), out=out)
    else:
        for oy, ox, pr in zip(kern.dy, kern.dx, kern.prof):
            np.maximum(out, ap[r + oy:r + oy + ny, r + ox:r + ox + nx] - pr, out=out)
    return out


def erode(tip, kern):
    """Surface the tool leaves: min over tip positions c within reach of tip(c) + prof(q - c).
    tip is +inf where the tool never goes."""
    if kern.flat:
        return -dilate(-tip, kern, -np.inf)
    ny, nx = tip.shape
    r = kern.rpx
    tp = np.pad(tip, r, constant_values=np.inf)
    out = np.full_like(tip, np.inf)
    for oy, ox, pr in zip(kern.dy, kern.dx, kern.prof):
        np.minimum(out, tp[r + oy:r + oy + ny, r + ox:r + ox + nx] + pr, out=out)
    return out


# ---------------------------------------------------------------- toolpath

@dataclass
class Plan:
    params: CamParams
    res: float
    moves: np.ndarray            # (N, 4): kind, x, y, z in the output frame
    xs: np.ndarray               # pixel centre x / y in the output frame
    ys: np.ndarray
    target: np.ndarray           # wanted surface (relative to the top, clamped at the depth limit)
    result: np.ndarray           # surface the toolpath leaves
    floor: float
    levels: int
    passes: int
    leftover: float              # share of the area left more than LEFT_TOL above the target
    leftover_mask: np.ndarray = field(repr=False, default=None)
    origin: tuple = (0.0, 0.0)
    overcut: float = 0.0         # share of the area cut more than OVER_TOL below the target
    overcut_mask: np.ndarray = field(repr=False, default=None)

    def lengths(self):
        """Path length per move kind, mm."""
        m = self.moves
        if len(m) < 2:
            return np.zeros(4)
        seg = np.linalg.norm(np.diff(m[:, 1:4], axis=0), axis=1)
        return np.bincount(m[1:, 0].astype(int), seg, minlength=4)

    def minutes(self, p=None):
        p = p or self.params
        L = self.lengths()
        return (L[RAPID] + L[TRAVEL]) / p.feed_travel + L[PLUNGE] / p.feed_plunge + L[CUT] / p.feed_cut


class Cam:
    """Holds a model and the height maps / cutter locations already worked out for it."""

    def __init__(self, model):
        self.model = model
        self._h = {}
        self._cl = {}

    def depth(self, p):
        return p.max_depth if p.max_depth > 0 else self.model.height

    def grid(self, p):
        ppr, cap = QUALITY[p.quality]
        w, h = (float(v) for v in self.model.size[:2])
        res = max(tool_reach(p, self.depth(p)) / ppr, 0.005, math.sqrt(max(w * h, 1e-9) / cap))
        return res, max(1, math.ceil(w / res)), max(1, math.ceil(h / res))

    def height(self, res, nx, ny):
        k = (res, nx, ny)
        if k not in self._h:
            self._h = {k: heightmap(self.model.tris, self.model.lo, res, nx, ny)}
        return self._h[k]

    def plan(self, p):
        m = self.model
        res, nx, ny = self.grid(p)
        H = self.height(res, nx, ny)
        depth = self.depth(p)
        floor = -depth
        target = np.maximum(np.where(np.isfinite(H), H - m.top, floor), floor)
        kern = tool_kernel(p, res, depth)
        ck = (res, nx, ny, p.tool_dia, p.tool_type, p.v_angle, p.tip_dia, floor, p.allowance)
        if ck not in self._cl:
            # allowance: place the tool as if it were that much wider (or narrower). The walls move out
            # (+) or in (-) by that much; flat tops and floors stay where they are
            cl = dilate(target, tool_kernel(p, res, depth, p.allowance), floor)
            # moves run in straight lines between pixel samples: lift each sample to the highest of its
            # 3x3 neighbours, so a line between two samples never dips into a wall between them
            cl = np.pad(cl, 1, mode="edge")
            cl = run_max(run_max(cl, 3).T, 3).T
            self._cl = {ck: np.minimum(cl, 0.0)}
        CL = self._cl[ck]

        ox = m.lo[0] if p.origin == "lower_left" else (m.lo[0] + m.hi[0]) / 2
        oy = m.lo[1] if p.origin == "lower_left" else (m.lo[1] + m.hi[1]) / 2
        xs = m.lo[0] + (np.arange(nx) + 0.5) * res - ox
        ys = m.lo[1] + (np.arange(ny) + 0.5) * res - oy

        along_y = p.direction == "y"
        A = CL.T if along_y else CL
        nrow = A.shape[0]
        base = max(p.tip_dia, MIN_DIA) if p.tool_type == "vbit" else p.tool_dia
        step = max(1, int(round(p.stepover * base / res)))
        rows = list(range(0, nrow, step))
        if rows[-1] != nrow - 1:
            rows.append(nrow - 1)
        # ridge left between two passes on a flat floor
        half = min(step * res / 2, tool_reach(p, depth))
        scallop = min(float(profile(p, np.array(half))), depth)
        clear = 0.2 + scallop
        link_max = max(2 * p.tool_dia, 2.0)
        safe = p.safe_z

        levels = []
        zmin = float(A[rows].min())
        z = -p.step_down
        while z > zmin + EPS:
            levels.append(z)
            z -= p.step_down
        if zmin < -EPS:
            levels.append(None)  # last pass follows the cutter location all the way down

        out = []          # (kind, row, col, z)
        cur = None

        def link(nxt, obst, Z, cutm):
            nonlocal cur
            r1, c1, z1 = nxt
            if cur is not None:  # next pass right beside: keep cutting across if it is all stock to cut
                r0, c0, _ = cur
                n = int(math.ceil(math.hypot(r1 - r0, c1 - c0))) + 1
                rr = np.rint(np.linspace(r0, r1, n)).astype(int)
                cc = np.rint(np.linspace(c0, c1, n)).astype(int)
                if math.hypot(r1 - r0, c1 - c0) * res <= link_max and cutm[rr, cc].all():
                    for r_, c_ in zip(rr[1:], cc[1:]):
                        out.append((CUT, int(r_), int(c_), float(Z[r_, c_])))
                    cur = nxt
                    return
            if cur is None:
                out.append((RAPID, r1, c1, safe))
                zt = safe
            else:
                r0, c0, z0 = cur
                n = int(math.ceil(math.hypot(r1 - r0, c1 - c0))) + 1
                rr = np.rint(np.linspace(r0, r1, n)).astype(int)
                cc = np.rint(np.linspace(c0, c1, n)).astype(int)
                zl = float(obst[rr, cc].max()) + clear
                if math.hypot(r1 - r0, c1 - c0) * res <= link_max and zl < safe:
                    zt = max(zl, z0)
                    if zt > z0:
                        out.append((RAPID, r0, c0, zt))
                    out.append((TRAVEL, r1, c1, zt))
                else:
                    out.append((RAPID, r0, c0, safe))
                    out.append((TRAVEL, r1, c1, safe))
                    zt = safe
            za = float(obst[r1, c1]) + clear
            if zt > za + 0.5:
                out.append((RAPID, r1, c1, za))
                zt = za
            out.append((PLUNGE if z1 < zt else CUT, r1, c1, z1))
            cur = nxt

        prev = 0.0
        for lv in levels:
            Z = A if lv is None else np.maximum(A, lv)
            obst = np.maximum(A, prev)  # stock still standing before this level, as a tip limit
            cutm = A < prev - EPS
            fwd = True
            for r in rows:
                cut = cutm[r]
                if not cut.any():
                    continue
                edges = np.flatnonzero(np.diff(np.r_[0, cut.astype(np.int8), 0]))
                runs = list(zip(edges[::2], edges[1::2] - 1))
                if not fwd:
                    runs = [(b, a) for a, b in reversed(runs)]
                for a, b in runs:
                    cols = np.arange(a, b + 1) if b >= a else np.arange(a, b - 1, -1)
                    zs = Z[r, cols]
                    keep = np.ones(len(zs), bool)
                    if len(zs) > 2:
                        keep[1:-1] = np.abs(zs[:-2] - 2 * zs[1:-1] + zs[2:]) > 1e-6
                    cols, zs = cols[keep], zs[keep]
                    link((r, int(cols[0]), float(zs[0])), obst, Z, cutm)
                    for c, zz in zip(cols[1:], zs[1:]):
                        out.append((CUT, r, int(c), float(zz)))
                    cur = (r, int(cols[-1]), float(zs[-1]))
                fwd = not fwd
            if lv is not None:
                prev = lv
        if cur is not None:
            out.append((RAPID, cur[0], cur[1], safe))

        mv = np.array(out, dtype=np.float64).reshape(-1, 4)
        if along_y:  # rows were x, columns y
            mv = np.column_stack([mv[:, 0], xs[mv[:, 1].astype(int)] if len(mv) else mv[:, 1],
                                  ys[mv[:, 2].astype(int)] if len(mv) else mv[:, 2], mv[:, 3]])
        else:
            mv = np.column_stack([mv[:, 0], xs[mv[:, 2].astype(int)] if len(mv) else mv[:, 2],
                                  ys[mv[:, 1].astype(int)] if len(mv) else mv[:, 1], mv[:, 3]])

        # what the passes leave: the tip goes over every cut pixel of the pass rows at CL
        tip = np.full_like(CL, np.inf)
        if along_y:
            sel = CL[:, rows]
            tip[:, rows] = np.where(sel < -EPS, sel, np.inf)
        else:
            sel = CL[rows]
            tip[rows] = np.where(sel < -EPS, sel, np.inf)
        result = np.minimum(erode(tip, kern), 0.0)
        # left over = higher than the model anywhere within LEFT_XY: a wall one pixel off or the small
        # steps a raster leaves on a sloped wall are not counted, a gap the tool cannot enter is
        near = dilate(target, disk_kernel(max(LEFT_XY, 2 * res), res), floor)
        left = result - near > LEFT_TOL + scallop
        over = target - result > OVER_TOL
        return Plan(p, res, mv, xs, ys, target, result, floor, len(levels), len(rows),
                    float(left.mean()), left, (ox, oy), float(over.mean()), over)


# ---------------------------------------------------------------- G-code

def _ascii(s):
    return re.sub(r"[^\x20-\x7e]", "?", s).replace("(", "[").replace(")", "]")


def gcode(plan, p=None, name="model"):
    p = p or plan.params
    tool = {"ball": f"ball end mill D{p.tool_dia:.3f} mm", "flat": f"flat end mill D{p.tool_dia:.3f} mm",
            "vbit": f"V-bit {p.v_angle:g} deg, tip D{p.tip_dia:.3f}, body D{p.tool_dia:.3f} mm"}[p.tool_type]
    w = plan.xs[-1] - plan.xs[0] + plan.res
    h = plan.ys[-1] - plan.ys[0] + plan.res
    L = [f"(stl2nc - {_ascii(name)})",
         f"(tool: {tool})",
         f"(step down {p.step_down:.3f} mm, stepover {p.stepover * 100:.0f}%, depth {-plan.floor:.3f} mm, "
         f"side allowance {p.allowance:+.3f} mm)",
         f"(feed: travel {p.feed_travel:g}, cut {p.feed_cut:g}, plunge {p.feed_plunge:g} mm/min)",
         f"(size X{w:.2f} Y{h:.2f} mm; Z0 = stock top; XY0 = {'lower-left' if p.origin == 'lower_left' else 'center'})",
         "G21 G90 G17 G94",
         f"G0 Z{p.safe_z:.3f}"]
    if p.spindle > 0:
        L.append(f"S{int(p.spindle)} M3")
    feed = {TRAVEL: p.feed_travel, PLUNGE: p.feed_plunge, CUT: p.feed_cut}
    last = {"G": None, "X": None, "Y": None, "Z": f"{p.safe_z:.3f}", "F": None}
    for k, x, y, z in plan.moves:
        k = int(k)
        words = []
        for ax, v in (("X", x), ("Y", y), ("Z", z)):
            s = f"{round(v, 3) + 0.0:.3f}"
            if s != last[ax]:
                words.append(ax + s)
                last[ax] = s
        if not words:
            continue
        g = "G0" if k == RAPID else "G1"
        if g != last["G"]:
            words.insert(0, g)
            last["G"] = g
        if k != RAPID:
            f = f"{feed[k]:g}"
            if f != last["F"]:
                words.append("F" + f)
                last["F"] = f
        L.append(" ".join(words))
    L += [f"G0 Z{p.safe_z:.3f}"]
    if p.spindle > 0:
        L.append("M5")
    L += ["G0 X0.000 Y0.000", "M30", ""]
    return "\n".join(L)


def save_nc(path, plan, p=None):
    text = gcode(plan, p, os.path.basename(path))
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return text.count("\n")


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description="STL -> CNC G-code (.nc), raster carving from the top")
    ap.add_argument("stl")
    ap.add_argument("nc")
    ap.add_argument("--tool", type=float, default=1.0, help="end mill diameter, mm")
    ap.add_argument("--ball", action="store_true", help="ball end mill (default flat)")
    ap.add_argument("--vbit", type=float, default=None, metavar="ANGLE",
                    help="V-bit with this included angle (degrees); --tool is then its body diameter")
    ap.add_argument("--tip", type=float, default=0.2, help="V-bit tip diameter, mm")
    ap.add_argument("--feed-travel", type=float, default=1000.0, help="이송속도 mm/min")
    ap.add_argument("--feed-cut", type=float, default=300.0, help="조각속도 mm/min")
    ap.add_argument("--feed-plunge", type=float, default=100.0, help="진입속도 mm/min")
    ap.add_argument("--step-down", type=float, default=0.3, help="1회 조각 깊이 mm")
    ap.add_argument("--allowance", type=float, default=0.0,
                    help="측면 가공 여유 mm: + leaves stock on the walls, - cuts into them")
    ap.add_argument("--depth", type=float, default=None, help="최대 가공 깊이 mm (default: auto)")
    ap.add_argument("--stepover", type=float, default=40, help="%% of the diameter")
    ap.add_argument("--safe-z", type=float, default=3.0)
    ap.add_argument("--spindle", type=int, default=12000)
    ap.add_argument("--along-y", action="store_true")
    ap.add_argument("--center", action="store_true", help="XY0 at the centre (default lower-left)")
    ap.add_argument("--quality", choices=list(QUALITY), default="normal")
    a = ap.parse_args()
    t0 = time.time()
    model = Model.load(a.stl)
    p = CamParams(tool_dia=a.tool, tool_type="vbit" if a.vbit else "ball" if a.ball else "flat",
                  v_angle=a.vbit or 30.0, tip_dia=a.tip, feed_travel=a.feed_travel,
                  feed_cut=a.feed_cut, feed_plunge=a.feed_plunge, step_down=a.step_down,
                  allowance=a.allowance, max_depth=auto_depth(model) if a.depth is None else a.depth, stepover=a.stepover / 100,
                  safe_z=a.safe_z, spindle=a.spindle, direction="y" if a.along_y else "x",
                  origin="center" if a.center else "lower_left", quality=a.quality)
    plan = Cam(model).plan(p)
    n = save_nc(a.nc, plan)
    print(f"{a.nc}: {n} lines, {plan.levels} levels x {plan.passes} passes, depth {-plan.floor:.2f} mm, "
          f"~{plan.minutes():.1f} min, left over {plan.leftover * 100:.1f}%, cut into {plan.overcut * 100:.1f}%  "
          f"({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
