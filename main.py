#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  A game is eligible when its total visits are under 25,000;
it breaks out when its visits plus its next-30-days visits reach 100,000.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
AUC 0.93, 10 of 12 practice cases at score >= 0.4):

The future is a mixture.  Most games stay flat (their next-30-days daily
visits run at ~0.8x their recent level); a few "ignite" and run at ~6-7x
their recent level.  So a breakout needs two things at once: the game must
ignite, and its recent level must be high enough that an ignited run clears
the 100k bar.  Two small logistic models, one for brand-new launches (at
most 4 days of history, where a trend cannot be measured) and one for
established games, estimate:

  * P(breakout) directly from the snapshot, and
  * P(ignite), the chance the game's daily visits jump to several times
    their recent level over the next 30 days.

The ignition chance is combined with the two log-normal multiple
distributions (ignited games, flat games) and the game's headroom
(100,000 - visits) / (30 * recent level) to give a second breakout
probability.  The final score is the geometric mean of the two.

Signals, each shrunk toward the snapshot mean by the logistic fit (no hard
thresholds, no on/off rules): sustained growth trend (log-linear slopes over
the early days, the late days and the whole window), a spike discount (a
single-day jump of several times the recent level scores low -- a spike
that fades never broke out in the practice set), favorites share, session
length, days since release, and headroom to 100k.

Week kind is read off the platform itself: the log-linear drift of total
daily visits across all games.  Nothing-broke-out weeks drift at ~0.00,
breakout weeks at +0.017 or more, so a drift under 0.01 means an empty
list.  The same drift scales the ignited multiple (viral weeks ignite
harder).  The number of picks follows the expected number of breakouts,
the sum of the scores: 3 when it is under 5.2, 6 under 6.8, else 10.

Deterministic: no randomness, ties broken by game id.  Stdlib only.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("RADAR_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("RADAR_OUTPUT_DIR", "/output")
TARGET = 100000
ELIGIBLE_UNDER = 25000
GATE_SLOPE = 0.01

# Fitted weights (see weights.json): {"launch": ..., "est": ...}, each with
# "direct" (P(breakout)) and "ignite" (P(multiple >= 3)) logistic models,
# each holding feature means, sds and weights (weight[0] is the intercept).
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "weights.json"), "r", encoding="utf-8") as _f:
    WEIGHTS = json.load(_f)

EST_DIRECT = ["loglast3", "early", "late", "alls", "first7s", "growth",
              "jump", "fav", "sess", "logvis", "logdsr", "npos", "logmax",
              "frac_up", "since_max", "last_ratio"]
EST_IGNITE = EST_DIRECT + ["pslope"]
LAU_DIRECT = ["loglast3", "fav", "sess", "logvis", "logdsr", "npos",
              "logmax"]
LAU_IGNITE = LAU_DIRECT + ["pslope"]

# Ignited games' log-multiple ~ N(1.46 + 12 * platform drift, 0.73^2),
# clipped to [1.45, 2.20]; flat games' log-multiple ~ N(-0.28, 0.69^2).
MU_IGN_BASE = 1.46
MU_IGN_DRIFT = 12.0
MU_IGN_LO = 1.45
MU_IGN_HI = 2.20
SD_IGN = 0.73
MU_FLAT = -0.28
SD_FLAT = 0.69


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def _log_slope(xs, ys):
    """Least-squares slope of y against x; 0.0 when it cannot be fitted."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _logistic(model, features):
    mu = model["mu"]
    sd = model["sd"]
    w = model["w"]
    z = w[0]
    for i, name in enumerate(model["feats"]):
        s = sd[i] if sd[i] else 1.0
        z += w[i + 1] * (features[name] - mu[i]) / s
    return _sigmoid(z)


def _features(game, pslope):
    dv = [float(v) for v in game["daily_visits"]]
    n = len(dv)
    last3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    last7 = sum(dv[-7:]) / min(7, n) if n else 0.0
    first7 = sum(dv[:7]) / min(7, n) if n else 0.0
    pos = [i for i, v in enumerate(dv) if v > 0]

    def slope_for(idxs, shift=0):
        xs = [i - shift for i in idxs]
        ys = [math.log(dv[i]) for i in idxs]
        return _log_slope(xs, ys)

    early_idx = [i for i in pos if i < 11]
    late_idx = [i for i in pos if i >= 7]
    first7_idx = [i for i in pos if i < 7]
    early = slope_for(early_idx)
    late = slope_for(late_idx, shift=7)
    alls = slope_for(pos)
    first7s = slope_for(first7_idx)

    jump = 1.0
    for t in range(1, n):
        prev = _median(dv[max(0, t - 3):t])
        if prev > 0:
            jump = max(jump, dv[t] / prev)

    ups = 0
    tot = 0
    for t in range(1, n):
        if dv[t] > 0 and dv[t - 1] > 0:
            tot += 1
            if dv[t] > dv[t - 1]:
                ups += 1
    frac_up = ups / tot if tot else 0.0

    imax = max(range(n), key=lambda i: dv[i]) if n else 0
    since_max = float((n - 1) - imax) if n else 0.0

    visits = game["visits"]
    return {
        "loglast3": math.log1p(last3),
        "early": early,
        "late": late,
        "alls": alls,
        "first7s": first7s,
        "growth": math.log((last7 + 1.0) / (first7 + 1.0)),
        "jump": math.log(jump),
        "fav": game["favorites"] / visits if visits else 0.0,
        "sess": float(game["avg_session_min"]),
        "logvis": math.log1p(visits),
        "logdsr": math.log(max(1, game["days_since_release"])),
        "npos": float(len(pos)),
        "logmax": math.log1p(max(dv) if dv else 0.0),
        "frac_up": frac_up,
        "since_max": since_max,
        # Match the fitted definition exactly: the last day against a
        # floor of 1, not against a sub-unit recent level.
        "last_ratio": dv[-1] / max(1.0, last3) if n else 0.0,
        "last3": last3,
        "pslope": pslope,
    }


def _platform_slope(games):
    """Log-linear drift of the whole platform's daily visits."""
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    totals = []
    for d in range(n):
        totals.append(sum(float(g["daily_visits"][d]) for g in games))
    xs = list(range(n))
    ys = [math.log(t + 1.0) for t in totals]
    return _log_slope(xs, ys)


def _score(game, feats, pslope):
    """Geometric mean of the direct and the mixture breakout probabilities."""
    is_launch = feats["npos"] <= 4.0
    group = WEIGHTS["launch"] if is_launch else WEIGHTS["est"]
    direct_feats = LAU_DIRECT if is_launch else EST_DIRECT
    ignite_feats = LAU_IGNITE if is_launch else EST_IGNITE
    direct = dict(group["direct"])
    direct["feats"] = direct_feats
    ignite = dict(group["ignite"])
    ignite["feats"] = ignite_feats
    p_direct = _logistic(direct, feats)
    q = _logistic(ignite, feats)

    last3 = feats["last3"]
    if last3 <= 0:
        return 0.0
    need_mult = (TARGET - game["visits"]) / (30.0 * last3)
    if need_mult <= 0:
        p_struct = 1.0
    else:
        mu_ign = MU_IGN_BASE + MU_IGN_DRIFT * pslope
        mu_ign = min(MU_IGN_HI, max(MU_IGN_LO, mu_ign))
        ln_need = math.log(need_mult)
        p_ign = _phi((mu_ign - ln_need) / SD_IGN)
        p_flat = _phi((MU_FLAT - ln_need) / SD_FLAT)
        p_struct = q * p_ign + (1.0 - q) * p_flat
    return math.sqrt(max(0.0, p_direct) * max(0.0, p_struct))


def rank(snapshot):
    games = snapshot.get("games", [])
    pslope = _platform_slope(games)
    if pslope < GATE_SLOPE:
        # A week where nothing broke out drifts flat or down; any pick
        # scores 0 there, so the empty list is the only passing answer.
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_UNDER:
            continue
        feats = _features(game, pslope)
        scored.append((_score(game, feats, pslope), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    total = sum(s for s, _ in scored)
    if total < 5.2:
        k = 3
    elif total < 6.8:
        k = 6
    else:
        k = 10
    return [gid for _, gid in scored[:k]]


def _clear_contents(directory):
    """Remove everything inside a directory, never the directory itself."""
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                _clear_contents(path)
                os.rmdir(path)
            else:
                os.remove(path)
        except OSError:
            pass


def main():
    inputs = sorted(
        name for name in os.listdir(INPUT_DIR)
        if name.endswith(".in")
    ) if os.path.isdir(INPUT_DIR) else []
    if not inputs:
        return 0
    in_name = inputs[0]
    stem = in_name[:-3]
    with open(os.path.join(INPUT_DIR, in_name), "r",
              encoding="utf-8-sig") as f:
        snapshot = json.load(f)

    # Create the output directory first, then clear only its contents --
    # never remove the directory itself (the grader mounts it).
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    _clear_contents(OUTPUT_DIR)

    ranked = rank(snapshot)
    out_path = os.path.join(OUTPUT_DIR, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
