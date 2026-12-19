"""Experimental motion compensation for comparing Algo 7 and 8.

Use stabilize(core.lgcr.Recon(src), core.lgcr.Recon(src, algo=8)) on
matching host clips. Both spatial results are required to locate edits.
This is an offline reference with one frame of lookahead. It never feeds a
stabilized frame back into the spatial reconstruction.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter
import vapoursynth as vs


TILE, PAD, SEARCH = 8, 2, 4
MARGIN = PAD + SEARCH


def _sample(a, y, x, n):
    """Bilinear sample at an integer or half-pixel offset."""
    i, j = int(y), int(x)
    z = a[i:i+n, j:j+n]
    if y != i:
        z = .5 * (z + a[i+1:i+n+1, j:j+n])
    if x != j:
        r = a[i:i+n, j+1:j+n+1]
        if y != i:
            r = .5 * (r + a[i+1:i+n+1, j+1:j+n+1])
        z = .5 * (z + r)
    return z


def _match(y, ref):
    """Find a unique luma match on a textured tile, including its halo."""
    n = TILE + 2 * PAD
    patch = y[SEARCH:-SEARCH, SEARCH:-SEARCH]
    if np.ptp(patch) < 32:
        return None
    windows = sliding_window_view(ref, (n, n))
    cost = np.abs(windows - patch).mean(axis=(-2, -1))
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    if cost[i, j] <= 2 and np.partition(cost.ravel(), 1)[1] >= cost[i, j] + 1:
        return int(i) - SEARCH, int(j) - SEARCH
    if cost[i, j] > 18:
        return None

    # Either frame may be sharper. Test both interpolation directions
    # around the four best integer matches before rejecting motion.
    candidates = {}
    for index in np.argpartition(cost.ravel(), 3)[:4]:
        i, j = np.unravel_index(index, cost.shape)
        for fy in (-.5, 0, .5):
            for fx in (-.5, 0, .5):
                mv = i + fy - SEARCH, j + fx - SEARCH
                if max(map(abs, mv)) > SEARCH:
                    continue
                forward = abs(patch - _sample(ref, i + fy, j + fx, n)).mean()
                reverse = abs(windows[i, j] - _sample(y, SEARCH - fy, SEARCH - fx, n)).mean()
                candidates[mv] = min(forward, reverse, candidates.get(mv, np.inf))
    first, second = sorted(candidates, key=candidates.get)[:2]
    if candidates[first] <= 3 and candidates[second] >= candidates[first] + 1:
        return first
    return None


def _correction(prev, cur, nxt):
    """Return one signed change in 8-bit units for both chroma channels."""
    sl = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
    y, raw, base, clean = (p[sl] for p in cur)
    active = abs(clean - raw) >= .25
    if not active.any():
        return None
    shifts, neighbors, targets = [], [], []
    persistent = np.ones_like(active)
    isolated = True
    for other in (prev, nxt):
        mv = _match(cur[0], other[0])
        if mv is None:
            return None
        dy, dx = mv
        shifts.append(mv)
        halo = [_sample(p, SEARCH + dy, SEARCH + dx, TILE + 2 * PAD) for p in other]
        neighbors.append(halo[1:3])
        luma, tint, color, corrected = (p[PAD:-PAD, PAD:-PAD] for p in halo)
        limit = 6 if int(dy) == dy and int(dx) == dx else 18
        active &= (abs(luma - y) <= limit) & (abs(raw - tint) <= 8) & (abs(base - color) <= 12)
        active &= raw * tint > 0
        persistent &= maximum_filter(abs(corrected - tint), size=3) >= .25
        isolated &= np.max(abs(halo[3] - halo[1])) < .25
        targets.append(corrected)

    # Equal sampling phases should have nearly identical chroma. Check
    # the halo too, to catch a color-only edit crossing a tile boundary.
    same_phase = all((a - b) % 2 == 0 for a, b in zip(*shifts))
    change = sum(abs(a - b) for a, b in zip(*neighbors))
    if change.max() >= (2 if same_phase else 10):
        return None
    # A painted line can trigger only on alternate sampling phases. If
    # neither aligned neighborhood shows an edit, restore this frame's
    # own color. Never borrow the neighbors' color for such a reversal.
    if isolated and same_phase:
        return np.where(active, raw - clean, 0.)
    target = .25 * (targets[0] + 2 * clean + targets[1])
    bounded = np.clip(target, np.minimum(0, raw), np.maximum(0, raw))
    return np.where(active & persistent, np.clip(bounded - clean, -3, 3), 0.)


def stabilize(plain: vs.VideoNode, protected: vs.VideoNode) -> vs.VideoNode:
    """Stabilize only pixels touched by spatial suppression. Pass Algo 7 first."""
    fmt = plain.format
    if (not fmt or not protected.format or fmt.id != protected.format.id or fmt.color_family != vs.YUV
            or fmt.subsampling_w or fmt.subsampling_h or plain.width != protected.width
            or plain.height != protected.height or plain.num_frames != protected.num_frames):
        raise ValueError("Expected matching fixed-format YUV444 clips")
    if any(getattr(node, "gpu_resident", False) for node in (plain, protected)):
        raise ValueError("This offline comparison requires host frames")
    if plain.num_frames < 3:
        return protected
    integer = fmt.sample_type == vs.INTEGER
    peak = (1 << fmt.bits_per_sample) - 1 if integer else 1
    offset = 1 << (fmt.bits_per_sample - 1) if integer else 0
    scale = 255. / peak

    def read(a, b, window):
        y, u, v = (np.asarray(a[k])[window].astype(float) for k in range(3))
        s, t = (np.asarray(b[k])[window].astype(float) for k in (1, 2))
        return (y * scale, (.5 * (u + v) - offset) * scale, .5 * (u - v) * scale,
                (.5 * (s + t) - offset) * scale)

    def process(n, f):
        prev, cur, nxt = f[1], f[3], f[5]
        if (n == 0 or n == plain.num_frames - 1 or cur.props.get("_SceneChangePrev")
                or cur.props.get("_SceneChangeNext") or prev.props.get("_SceneChangeNext")
                or nxt.props.get("_SceneChangePrev")):
            return cur
        # Find sparse tiles in integer space before converting any patches.
        diff = (np.asarray(f[2][1]) != np.asarray(cur[1])) | (np.asarray(f[2][2]) != np.asarray(cur[2]))
        out = None
        for y, x in np.unique(np.argwhere(diff) // TILE, axis=0) * TILE:
            if min(y, x, plain.height - y - TILE, plain.width - x - TILE) < MARGIN:
                continue
            window = np.s_[y-MARGIN:y+TILE+MARGIN, x-MARGIN:x+TILE+MARGIN]
            delta = _correction(*(read(a, b, window) for a, b in zip(f[::2], f[1::2])))
            if delta is None:
                continue
            sl = np.s_[y:y+TILE, x:x+TILE]
            u, v = (np.asarray(cur[p])[sl].astype(float) for p in (1, 2))
            delta /= scale
            if integer:
                delta = np.clip(np.rint(delta), -np.minimum(u, v), peak - np.maximum(u, v))
            if not delta.any():
                continue
            if out is None:
                out = cur.copy()
            np.asarray(out[1])[sl] = u + delta
            np.asarray(out[2])[sl] = v + delta
        return cur if out is None else out

    clips = [plain[:1] + plain[:-1], protected[:1] + protected[:-1], plain, protected,
             plain[1:] + plain[-1:], protected[1:] + protected[-1:]]
    return protected.std.ModifyFrame(clips=clips, selector=process)
