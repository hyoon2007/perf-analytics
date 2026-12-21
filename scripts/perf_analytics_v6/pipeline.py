"""v6 anomaly-report pipeline (converted from anomaly_report_pipeline_v6_9.ipynb).

Faithful transplant of the known-good notebook. Deterministic analysis + model
evidence + gateway-LLM verbalization with a self-validating retry loop. The only
behavioral changes vs the notebook:
  * LLM access goes through perf_analytics.llm_gateway (shared with the v1 path)
  * run_v6() takes the CSV path and config as arguments and RETURNS the report
    artifacts; email sending and file moves are the runner's job.
Do not "clean up" the analysis functions — they are validated as-is.
"""
from __future__ import annotations

import json
import os
import re
import re as _re
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import shap
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from perf_analytics.llm_gateway import GatewayConfig, GatewayClient

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Dataset-agnostic configuration (from notebook Cell 1). Runtime values
# (csv path, processed dir, email) are run_v6() arguments, not globals.
# ---------------------------------------------------------------------------
TIMER_COL, LABEL_COL = "timer", "label"
PRIMARY_DIM   = "page_group"
SECONDARY_DIMS = ["country", "connectiontype", "deviceType", "isp"]
CATEGORICAL   = ["page_group", "country", "deviceType", "os", "browser", "protocol",
                 "connectiontype", "origin_flag", "isp", "landingpage", "paidmedia",
                 "referrer_present"]
DELIVERY_NUMERIC = ["deviceMemory", "rtt", "cacherate", "cdncacherate", "transferbyte",
                    "bodysize", "requestcount", "origintime", "edgetime"]
ARTIFACT_MS       = 60_000
SEVERITY_FLOOR_MS = 50
SAMPLE_DRIFT_TOL  = 3.0
MIN_SEG_N         = 300
MIN_SHARE_PP      = 3.0          # v6.9.19: raised (was 1.0) — min share_delta_pp to count as "gained share"
MAX_FOCUS         = 3
FEATURE_LABEL_OVERRIDES = {}

MAX_ATTEMPTS = 4

# ---------------------------------------------------------------------------
# Shared gateway LLM binding (replaces notebook Cells 1b/1c/12 call_llm)
# ---------------------------------------------------------------------------
_CLIENT: GatewayClient | None = None

def call_llm(prompt, timeout=300, json_mode=False, max_tokens=None):
    if _CLIENT is None:
        raise RuntimeError("LLM client not initialised; call run_v6() which sets it up.")
    return _CLIENT.chat(prompt, timeout=timeout, json_mode=json_mode, max_tokens=max_tokens)

def list_models(timeout=60):
    if _CLIENT is None:
        raise RuntimeError("LLM client not initialised.")
    return _CLIENT.list_models(timeout=timeout)



# ========================================================================
# Cell 2 — Core statistical modules (v6.8)
"""Core deterministic analysis functions for the LCP anomaly report pipeline.

Design principles (generic, not dataset-specific):
- No hardcoded page names, countries, or segments. All "top movers" are discovered.
- Every reported number is computed here and carried into a findings dict; the
  LLM only verbalizes findings and is validated against the allowed-number set.
"""
import re
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------- page groups
def derive_page_group(url_series: pd.Series, top_k: int = 15) -> pd.Series:
    """Extract a coarse page group from URL paths, generic to any site.

    Takes the first path segment after an (optional) short locale segment.
    Groups outside the top_k by traffic volume are folded into 'other'.
    """
    def _seg(u):
        if not isinstance(u, str):
            return "unknown"
        m = re.match(r"^https?://[^/]+/(.*)$", u)
        if not m:
            return "unknown"
        parts = [p for p in m.group(1).split("/") if p]
        if not parts:
            return "home"
        # treat a leading 1-5 char alnum segment as locale (uk, in, sec, latin...)
        if len(parts) >= 2 and re.fullmatch(r"[a-z_\-]{1,5}", parts[0]):
            return parts[1].split("?")[0] or "home"
        return parts[0].split("?")[0] or "home"
    seg = url_series.map(_seg)
    top = seg.value_counts().head(top_k).index
    return seg.where(seg.isin(top), "other")


# ------------------------------------------------------------- window stats
def compute_window_stats(df, timer_col="timer", label_col="label",
                         n_boot=300):
    out = {}
    for lab, key in [(0, "normal"), (1, "anomaly")]:
        s = df.loc[df[label_col] == lab, timer_col]
        out[key] = {
            "count": int(len(s)),
            "mean": round(float(s.mean()), 1),
            "p50": round(float(s.quantile(.50)), 1),
            "p75": round(float(s.quantile(.75)), 2),
            "p90": round(float(s.quantile(.90)), 1),
            "p95": round(float(s.quantile(.95)), 1),
            "p99": round(float(s.quantile(.99)), 1),
        }
    d75 = out["anomaly"]["p75"] - out["normal"]["p75"]
    out["delta_p75_ms"] = round(d75, 2)
    out["delta_p75_pct"] = round(d75 / out["normal"]["p75"] * 100, 2)

    a = df.loc[df[label_col] == 1, timer_col].to_numpy()
    n = df.loc[df[label_col] == 0, timer_col].to_numpy()
    mw = stats.mannwhitneyu(a, n, alternative="two-sided")
    out["mannwhitney_p"] = float(mw.pvalue)

    # bootstrap CI on the p75 difference
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = (np.quantile(RNG.choice(a, len(a)), .75)
                    - np.quantile(RNG.choice(n, len(n)), .75))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out["delta_p75_ci95"] = [round(float(lo), 1), round(float(hi), 1)]
    out["delta_significant"] = bool(lo > 0 or hi < 0)
    return out


def classify_severity(win, abs_floor_ms=50):
    """Severity from the p75 delta, gated by significance and an absolute floor."""
    d, pct = win["delta_p75_ms"], win["delta_p75_pct"]
    if not win["delta_significant"] or abs(d) < abs_floor_ms:
        return "none", "No statistically meaningful change in p75."
    if pct < 0:
        return "improved", "p75 improved versus the normal window."
    if pct < 2:
        return "info", "Very small p75 increase; monitoring only."
    if pct < 5:
        return "low", "Small but significant p75 increase."
    if pct < 15:
        return "warning", "Meaningful p75 degradation."
    return "critical", "Severe p75 degradation."


# ---------------------------------------------------------------- outliers
def audit_outliers(df, timer_col="timer", label_col="label",
                   artifact_ms=60_000):
    """Quantify extreme-tail beacons (likely background-tab artifacts) and
    their influence on the mean, per window."""
    res = {"artifact_threshold_ms": artifact_ms, "windows": {}}
    for lab, key in [(0, "normal"), (1, "anomaly")]:
        s = df.loc[df[label_col] == lab, timer_col]
        art = s[s > artifact_ms]
        mean_all = float(s.mean())
        mean_clean = float(s[s <= artifact_ms].mean()) if (s <= artifact_ms).any() else np.nan
        res["windows"][key] = {
            "artifact_count": int(len(art)),
            "artifact_share_pct": round(len(art) / len(s) * 100, 3),
            "max_timer_ms": int(s.max()),
            "mean_all_ms": round(mean_all, 1),
            "mean_excl_artifacts_ms": round(mean_clean, 1),
            "mean_inflation_ms": round(mean_all - mean_clean, 1),
        }
    return res


# ------------------------------------------------------------ decomposition
def mix_within_decomposition(df, dim, timer_col="timer", label_col="label",
                             stat="mean"):
    """Oaxaca-style decomposition of the overall change in `stat` of timer
    into composition (mix) and within-segment effects along `dim`.
    `dim` may be a column name or a list of columns (joint segments)."""
    if isinstance(dim, (list, tuple)):
        key = df[list(dim)].astype(str).agg("|".join, axis=1)
        dim_name = "x".join(dim)
    else:
        key, dim_name = df[dim].astype(str), dim
    agg = "mean" if stat == "mean" else "median"
    g0 = df[df[label_col] == 0].groupby(key[df[label_col] == 0])[timer_col].agg(["count", agg])
    g1 = df[df[label_col] == 1].groupby(key[df[label_col] == 1])[timer_col].agg(["count", agg])
    j = g0.join(g1, lsuffix="0", rsuffix="1", how="outer").fillna(0)
    j["s0"] = j["count0"] / max(j["count0"].sum(), 1)
    j["s1"] = j["count1"] / max(j["count1"].sum(), 1)
    mix = float(((j.s1 - j.s0) * j[f"{agg}0"]).sum())
    within = float((j.s1 * (j[f"{agg}1"] - j[f"{agg}0"])).sum())
    total = float(df.loc[df[label_col] == 1, timer_col].agg(agg)
                  - df.loc[df[label_col] == 0, timer_col].agg(agg))
    return {"dim": dim_name, "stat": stat, "total_delta_ms": round(total, 1),
            "mix_effect_ms": round(mix, 1), "within_effect_ms": round(within, 1)}


def top_movers(df, dim, timer_col="timer", label_col="label",
               min_n=200, top=5):
    """Discover segments whose traffic share or internal p75 moved the most."""
    n0 = (df[label_col] == 0).sum()
    n1 = (df[label_col] == 1).sum()
    rows = []
    for val, sub in df.groupby(dim, dropna=False):
        c0 = (sub[label_col] == 0).sum()
        c1 = (sub[label_col] == 1).sum()
        if c0 < min_n or c1 < min_n:
            continue
        p75_0 = sub.loc[sub[label_col] == 0, timer_col].quantile(.75)
        p75_1 = sub.loc[sub[label_col] == 1, timer_col].quantile(.75)
        med_0 = sub.loc[sub[label_col] == 0, timer_col].median()
        med_1 = sub.loc[sub[label_col] == 1, timer_col].median()
        rows.append({
            "segment": str(val), "n_normal": int(c0), "n_anomaly": int(c1),
            "share_normal_pct": round(c0 / n0 * 100, 2),
            "share_anomaly_pct": round(c1 / n1 * 100, 2),
            "share_delta_pp": round(c1 / n1 * 100 - c0 / n0 * 100, 2),
            "p75_normal": round(float(p75_0), 1),
            "p75_anomaly": round(float(p75_1), 1),
            "p75_delta_ms": round(float(p75_1 - p75_0), 1),
            "median_normal": round(float(med_0), 1),
            "median_anomaly": round(float(med_1), 1),
        })
    t = pd.DataFrame(rows)
    if t.empty:
        return {"dim": dim, "share_movers": [], "perf_movers": []}
    overall_p75_normal = df.loc[df[label_col] == 0, timer_col].quantile(.75)
    t["slow_segment"] = t["p75_normal"] > overall_p75_normal
    share_movers = t.reindex(t["share_delta_pp"].abs()
                             .sort_values(ascending=False).index).head(top)
    perf_movers = t.reindex(t["p75_delta_ms"].abs()
                            .sort_values(ascending=False).index).head(top)
    return {"dim": dim,
            "share_movers": share_movers.to_dict("records"),
            "perf_movers": perf_movers.to_dict("records")}


def localization_check(df, dim, segment, timer_col="timer", label_col="label"):
    """Is the sitewide p75 change fully explained by one segment?
    Reports overall / segment-only / segment-excluded p75 shifts."""
    def p75s(d):
        return (round(float(d.loc[d[label_col] == 0, timer_col].quantile(.75)), 1),
                round(float(d.loc[d[label_col] == 1, timer_col].quantile(.75)), 1))
    inseg = df[df[dim].astype(str) == str(segment)]
    exseg = df[df[dim].astype(str) != str(segment)]
    o0, o1 = p75s(df); i0, i1 = p75s(inseg); e0, e1 = p75s(exseg)
    return {"dim": dim, "segment": str(segment),
            "overall_p75": [o0, o1], "segment_p75": [i0, i1],
            "excluded_p75": [e0, e1],
            # localized: the rest of the site did not move in the same
            # direction by more than 35% of the overall shift (signed test,
            # so an improvement outside the segment still counts as localized)
            "localized": bool((e1 - e0) < 0.35 * (o1 - o0) if (o1 - o0) > 0
                              else (e1 - e0) > 0.35 * (o1 - o0) if (o1 - o0) < 0
                              else False)}


# ------------------------------------------------------- behavioral signals
def behavior_signals(df, label_col="label",
                     landing_col="landingpage", referrer_col="referrer",
                     clientcache_col="cacherate", transfer_col="transferbyte",
                     conn_col="connectiontype", cellular_value="Cellular"):
    """Generic audience-composition signals. Flags a 'new-visitor influx'
    pattern when session-entry share rises while referrer presence and
    client cache rate fall together. Column names are parameters so the
    module ports to other beacon schemas."""
    sig = {}
    for lab, key in [(0, "normal"), (1, "anomaly")]:
        d = df[df[label_col] == lab]
        sig[key] = {
            "landing_share_pct": round(float((d[landing_col] == True).mean()) * 100, 1)
                                  if landing_col in d else None,
            "referrer_present_pct": round(float(d[referrer_col].notna().mean()) * 100, 1)
                                  if referrer_col in d else None,
            "client_cacherate_median": round(float(d[clientcache_col].median()), 1)
                                  if clientcache_col in d else None,
            "transferbyte_median": int(d[transfer_col].median())
                                  if transfer_col in d else None,
            "cellular_share_pct": round(float((d[conn_col] == cellular_value).mean()) * 100, 1)
                                  if conn_col in d else None,
        }
    n, a = sig["normal"], sig["anomaly"]
    checks = []
    if n["landing_share_pct"] is not None:
        checks.append(a["landing_share_pct"] - n["landing_share_pct"] > 2)
    if n["referrer_present_pct"] is not None:
        checks.append(n["referrer_present_pct"] - a["referrer_present_pct"] > 2)
    if n["client_cacherate_median"] not in (None, 0):
        checks.append(a["client_cacherate_median"]
                      < 0.8 * n["client_cacherate_median"])
    sig["new_visitor_influx"] = bool(checks and sum(checks) >= 2)
    return sig


# -------------------------------------------------------- delivery health
def delivery_health(df, label_col="label", tol_pct=15,
                    metrics=("edgetime", "origintime", "cdncacherate"),
                    origin_flag_col="origin_flag",
                    waiting_col="waiting", wait_floor_ms=50.0):
    """CDN/origin health check: verdict is 'clean' unless a delivery metric
    degrades beyond tolerance in the anomaly window.

    v6.9.15 (Gap 1): a paint metric (FCP/LCP) can only be delivery-driven if the
    actual user-experienced first-byte time (`waiting`/TTFB) rose. `origintime`
    is a median over the origin-hit MINORITY (often ~10% of traffic) and can rise
    while overall first-byte time does not — which previously fired a spurious
    'delivery_regression' on a purely front-end regression. So when `waiting` is
    available and did NOT rise by at least `wait_floor_ms`, delivery is not the
    driver and the verdict is overridden to 'clean'. When the analyzed metric IS
    waiting (waiting == timer), a real waiting alert has waiting rising and is
    never suppressed; when `waiting` is absent (older data) behaviour is
    unchanged."""
    res = {"metrics": {}, "issues": []}
    # v6.9.24: response-TIME metrics use p75 — the report's standard statistic. A
    # median is dominated by edge cache-hits (~0-1 ms: ~36% of beacons on the 9-9
    # FCP sample), so it read edge time as "1 ms -> 59 ms" and hid the real move
    # (p75 82 -> 241 ms). cdncacherate is a RATE, not a duration, so it keeps its
    # median. Keys are the neutral 'normal'/'anomaly' (no longer '..._median').
    def _agg(series, metric):
        s = pd.to_numeric(series, errors="coerce").dropna()
        if not len(s):
            return float("nan")
        return float(np.nanpercentile(s, 75)) if metric in ("edgetime", "origintime") \
            else float(s.median())
    for m in metrics:
        if m not in df:
            continue
        m0 = _agg(df.loc[df[label_col] == 0, m], m)
        m1 = _agg(df.loc[df[label_col] == 1, m], m)
        res["metrics"][m] = {"normal": round(m0, 1),
                             "anomaly": round(m1, 1),
                             "delta": round(m1 - m0, 1)}
        worse = (m1 > m0 * (1 + tol_pct / 100)) if m != "cdncacherate" \
            else (m1 < m0 * (1 - tol_pct / 100))
        base_floor = 20 if m != "cdncacherate" else 0
        if worse and max(m0, m1) > base_floor:
            res["issues"].append(m)
    if origin_flag_col in df:
        o0 = float((df.loc[df[label_col] == 0, origin_flag_col] == "Y").mean()) * 100
        o1 = float((df.loc[df[label_col] == 1, origin_flag_col] == "Y").mean()) * 100
        res["metrics"]["origin_traffic_share_pct"] = {
            "normal": round(o0, 1), "anomaly": round(o1, 1),
            "delta": round(o1 - o0, 1)}
        if o1 > o0 + 5:
            res["issues"].append("origin_traffic_share")
    res["verdict"] = "degraded" if res["issues"] else "clean"
    # v6.9.15 (Gap 1): waiting-based attribution gate (see docstring).
    if waiting_col in df:
        def _p75(s):
            s = pd.to_numeric(s, errors="coerce").dropna()
            return float(np.nanpercentile(s, 75)) if len(s) else float("nan")
        wn = _p75(df.loc[df[label_col] == 0, waiting_col])
        wa = _p75(df.loc[df[label_col] == 1, waiting_col])
        wd = round(wa - wn, 1) if (wn == wn and wa == wa) else None
        res["waiting_p75"] = {"normal": None if wn != wn else round(wn, 1),
                              "anomaly": None if wa != wa else round(wa, 1),
                              "delta": wd}
        if res["verdict"] == "degraded" and wd is not None and wd < wait_floor_ms:
            res["verdict"] = "clean"
            res["suppressed_by_waiting"] = True
    return res


# ============================ v3 additions ============================
import re as _re

def representative_urls(frame, group_col="page_group", url_col="url"):
    """Most canonical concrete URL per page group. Prefers the shallowest
    path depth (fewest segments = landing/section root), tie-broken by
    frequency. Query strings and fragments are stripped. Generic to any site."""
    mapping = {}
    if url_col not in frame:
        return mapping
    for grp, sub in frame.groupby(group_col):
        urls = (sub[url_col].dropna().astype(str)
                .map(lambda u: u.split("?")[0].split("#")[0]))
        if urls.empty:
            continue
        vc = urls.value_counts()
        cand = vc.head(8).index.tolist()
        def _depth(u):
            return len([p for p in _re.sub(r"^https?://[^/]+", "", u).split("/") if p])
        mapping[str(grp)] = sorted(cand, key=lambda u: (_depth(u), -int(vc[u])))[0]
    return mapping


def composite_verdict_flags(focus, within_floor_ms=80):
    """Detect whether the focus segment ALSO degraded on its own (a real
    within-segment regression) on top of gaining traffic share. Measured on
    the focus segment's OWN median and p75 deltas — not the site-wide
    decomposition, which nets across many groups and hides local regressions.
    Upgrades a pure 'traffic_mix_shift' verdict to a composite one so the
    within-segment signal is never lost."""
    if not focus:
        return {"within_regression": False, "focus_median_delta_ms": 0.0,
                "focus_p75_delta_ms": 0.0}
    med_d = float(focus.get("median_anomaly", 0) - focus.get("median_normal", 0))
    p75_d = float(focus.get("p75_delta_ms", 0))
    return {"within_regression": bool(med_d >= within_floor_ms
                                      or p75_d >= within_floor_ms),
            "focus_median_delta_ms": round(med_d, 1),
            "focus_p75_delta_ms": round(p75_d, 1)}


# ============ v6.9.2: focus sub-segment (audience/device) breakdown ============
def mem_bucket(v):
    """Coarse device-memory buckets, used both for the focus breakdown and for
    the interacted mix/within decomposition (keeps cells dense)."""
    try:
        m = float(v)
    except (TypeError, ValueError):
        return "na"
    return "low(<=2GB)" if m <= 2 else "mid(4GB)" if m <= 4 else "high(>=8GB)"


def rtt_bucket(v):
    """Coarse network round-trip-time buckets — a network-quality axis for the
    decomposition and breakdown (a shift toward high-latency users is a
    composition effect, not a page slowdown)."""
    try:
        r = float(v)
    except (TypeError, ValueError):
        return "na"
    return "rtt<=0" if r <= 0 else "rtt 1-50" if r <= 50 else "rtt 51-150" if r <= 150 else "rtt>150"


def isp_dc_bucket(isp_series):
    """v6.9.37 (#10c): coarse 2-value ISP bucket (datacenter vs other) for the
    mix/within decomposition basis. `isp` is a free-text network NAME with thousands
    of distinct values — far too sparse for a DFL cell key — so collapse it to
    whether the network is a known hosting/datacenter provider (reusing the #10b
    fragment list). This lets a BASELINED shift toward datacenter traffic read as MIX
    rather than a genuine page slowdown, closing the gap #10a's unbaselined gate does
    not cover (origin_flag, the delivery axis, is added alongside in ENV_EXTRA_DIMS).
    Empty fragment list -> all 'other' (a single-value column contributes nothing to
    the decomposition; advisory, never fatal)."""
    frags = load_datacenter_networks()
    if not frags:
        return isp_series.map(lambda _v: "other")
    cache = {}
    def _b(v):
        if v not in cache:
            lv = str(v).lower()
            cache[v] = "datacenter" if any(f in lv for f in frags) else "other"
        return cache[v]
    return isp_series.map(_b)


_BREAKDOWN_LABELS = {
    "paidmedia": {"True": "paid-media (ad) entries", "False": "non-paid entries"},
    "connectiontype": {"Cellular": "cellular connections", "Cable/DSL": "cable/DSL connections",
                       "Corporate": "corporate networks", "": "unknown-connection traffic"},
    "mem_bucket": {"low(<=2GB)": "low-memory (<=2GB) devices", "mid(4GB)": "4GB-memory devices",
                   "high(>=8GB)": "high-memory (>=8GB) devices"},
    "rtt_bucket": {"rtt<=0": "near-zero-RTT connections", "rtt 1-50": "low-latency (1-50ms RTT) users",
                   "rtt 51-150": "mid-latency (51-150ms RTT) users", "rtt>150": "high-latency (>150ms RTT) users"},
    "deviceType": {"Mobile": "mobile devices", "Desktop": "desktop devices", "Tablet": "tablets"},
}


def _breakdown_label(dim, seg):
    if dim == "country":
        return humanize_region(seg)
    if dim == "isp":
        return f"{seg} network"
    return _BREAKDOWN_LABELS.get(dim, {}).get(str(seg), str(seg))


def focus_breakdown(focus_df, dims, focus_p75_normal, timer_col="timer",
                    label_col="label", min_n=100, min_share_pp=1.0, top=3):
    """Within the focus page type, find the audience/device sub-segments whose
    share GREW and that are SLOWER than the focus — the composition shift that
    actually pushed the focus section's aggregate up (e.g. more paid-media,
    lower-memory, or India traffic on a slow product page). Returns the top
    movers across all dims, ranked by contribution (share gain x slowness).

    v6.9.9: "slower" is judged on the WORSE of the two windows (max of normal /
    anomaly p75). The old test used the NORMAL window only, so a sub-segment that
    was average in the baseline but blew up in the anomaly window (e.g. a US
    datacenter influx that went 2,654 -> 18,652 ms) was filtered out even though
    it drove the whole rise. Using max() barely changes already-slow segments
    (their max is still ~normal) and only ADDS the anomaly-exploded ones."""
    cands = []
    for dim in dims:
        if dim not in focus_df:
            continue
        mv = top_movers(focus_df, dim, timer_col, label_col, min_n=min_n)
        for r in mv["share_movers"]:
            worst_p75 = max(r["p75_normal"], r["p75_anomaly"])
            if r["share_delta_pp"] < min_share_pp or worst_p75 <= focus_p75_normal:
                continue  # only sub-segments that GREW and are slower than the focus itself
            cands.append({
                "dim": dim, "segment": str(r["segment"]),
                "human_label": _breakdown_label(dim, r["segment"]),
                "share_normal_pct": r["share_normal_pct"], "share_anomaly_pct": r["share_anomaly_pct"],
                "share_delta_pp": r["share_delta_pp"],
                "p75_normal": r["p75_normal"], "p75_anomaly": r["p75_anomaly"],
                "contribution_score": round(r["share_delta_pp"] / 100.0 * (worst_p75 - focus_p75_normal), 1),
            })
    cands.sort(key=lambda x: -x["contribution_score"])
    return cands[:top]


def robust_decomp(df, base_key, extra_dims, q=0.75, timer_col="timer",
                  label_col="label", min_support=85.0):
    """Interacted-cell DFL decomposition that controls for MORE environment axes
    (connection type, RTT, ...) when it can do so reliably. Adding dimensions
    reduces omitted-composition bias but makes cells sparser; below `min_support`
    (fraction of anomaly traffic that has a normal-window counterpart) the split
    becomes unreliable, so extra dims are dropped one at a time — least-priority
    first (pass `extra_dims` in priority order) — until support recovers, falling
    back to `base_key` only. Returns the decomposition dict plus `_key_used`."""
    extra = [d for d in extra_dims if d in df]
    for k in range(len(extra), -1, -1):
        key = list(base_key) + extra[:k]
        dec = quantile_decomposition(df, key, q=q, timer_col=timer_col, label_col=label_col)
        if k == 0 or dec["common_support_pct"] >= min_support:
            dec["_key_used"] = key
            return dec
    dec = quantile_decomposition(df, list(base_key), q=q, timer_col=timer_col, label_col=label_col)
    dec["_key_used"] = list(base_key)
    return dec


# priority order; dropped last-first (robust_decomp drops the trailing dim first
# when common support is thin). v6.9.37 (#10c): origin_flag (cache-offload delivery
# axis) + isp_bucket (datacenter vs other) APPENDED as the lowest-priority extras, so
# they are controlled only when the richer key still clears min_support; otherwise the
# chain falls back to EXACTLY the prior [connectiontype, rtt_bucket] key — existing
# reports unchanged unless the datacenter/offload decomposition is reliable.
ENV_EXTRA_DIMS = ["connectiontype", "rtt_bucket", "origin_flag", "isp_bucket"]


def focus_regression_split(focus_df, timer_col="timer", label_col="label",
                           base_dims=("country", "mem_bucket", "paidmedia"),
                           extra_dims=ENV_EXTRA_DIMS, abs_floor_ms=50, min_support=85.0):
    """Split a focus page type's OWN p75 change into (a) a shift in its internal
    traffic mix (more India / low-memory / paid / high-latency traffic inside it)
    vs (b) a genuine same-audience slowdown, via the environment-controlled DFL
    decomposition. `genuine_regression` is True only when the genuine part is BOTH
    material AND the larger of the two — so a rise driven mostly by an internal
    mix shift (including a shift toward slow-network/ISP users) is not labelled
    'the page slowed on its own'."""
    base = [d for d in base_dims if d in focus_df]
    if not base or (focus_df[label_col] == 1).sum() == 0 or (focus_df[label_col] == 0).sum() == 0:
        return {"mix_effect_ms": 0.0, "within_effect_ms": 0.0, "genuine_regression": False}
    dec = robust_decomp(focus_df, base, extra_dims, q=0.75, timer_col=timer_col,
                        label_col=label_col, min_support=min_support)
    mat = effect_materiality(dec, abs_floor_ms=abs_floor_ms)
    within, mix = dec["within_effect_ms"], dec["mix_effect_ms"]
    return {"mix_effect_ms": mix, "within_effect_ms": within,
            "common_support_pct": dec.get("common_support_pct"),
            "genuine_regression": bool(mat.get("within_material") and within >= mix)}


# Per-metric "got heavier" thresholds for a NAMED page type. Request count moves
# in coarse whole-request steps, so a smaller relative move is already meaningful
# (5%); byte-weight metrics are noisier run-to-run, so they need a larger move
# (10%) before we call the page genuinely heavier. The catch-all 'other' bucket
# blends many page types, making its resource medians unreliable, so it keeps the
# stricter uniform RESOURCE_FLOOR_OTHER instead of these per-metric floors.
RESOURCE_FLOORS = {"requestcount": 0.05, "bodysize": 0.10, "transferbyte": 0.10}
RESOURCE_FLOOR_OTHER = 0.15

_RESOURCE_LABELS = {"requestcount": "request count",
                    "bodysize": "page weight (bytes)",
                    "transferbyte": "bytes transferred"}


def resource_probe(seg_df, metrics, label_col="label", rel_floor=0.15, floors=None):
    """For a genuinely-regressed page type, did the PAGE get heavier (more bytes /
    requests) — pointing to a content/third-party change — or stay the same weight
    (an execution/infra-side slowdown)? Reports each metric's normal vs anomaly
    median and % change. A metric counts as heavier when it rises past its own
    floor (per-metric via `floors`, else the uniform `rel_floor`); `heavier` is
    True if ANY metric crossed, and `exceeded` lists EVERY metric that did so the
    report can name all of them, not just one."""
    floors = floors or {}
    out, heavier, exceeded = {}, False, []
    n_rows = seg_df[seg_df[label_col] == 0]
    a_rows = seg_df[seg_df[label_col] == 1]
    for m in metrics:
        if m not in seg_df:
            continue
        n = n_rows[m].median()
        a = a_rows[m].median()
        if n is None or a is None or (isinstance(n, float) and np.isnan(n)) or (isinstance(a, float) and np.isnan(a)):
            continue
        delta_pct = (a - n) / n * 100 if n else 0.0
        thr = floors.get(m, rel_floor)
        crossed = bool(n and (a - n) / n >= thr)
        out[m] = {"normal_median": round(float(n), 1), "anomaly_median": round(float(a), 1),
                  "delta_pct": round(delta_pct, 1), "floor_pct": round(thr * 100, 1),
                  "exceeded": crossed}
        if crossed:
            heavier = True
            exceeded.append(m)
    out["heavier"] = heavier
    out["exceeded"] = exceeded
    return out


def resource_change_phrase(rp, metrics):
    """Readable 'metric N to M (+X%)' clause for the given metrics, using the
    medians/percentages resource_probe already put in findings (so every number is
    whitelisted). Used to name ALL threshold-crossing resource metrics."""
    parts = []
    for m in metrics:
        d = rp.get(m)
        if not d:
            continue
        parts.append(f"{_RESOURCE_LABELS.get(m, m)} {fmt_num(d['normal_median'])} to "
                     f"{fmt_num(d['anomaly_median'])} ({d['delta_pct']:+}%)")
    return "; ".join(parts)


def new_segment_probe(df, dims, timer_col="timer", label_col="label",
                      min_normal_n=150, min_anom_share=3.0, surge_ratio=5.0,
                      min_notable_pp=10.0):
    """Detect environment segments whose share moved enough to matter, tagged by
    KIND so the two downstream uses stay separate:

    * `surge_kind="unbaselined"` — little/no normal-window baseline to reweight
      against (normal count < min_normal_n, OR anomaly share >= surge_ratio x
      normal share). The DFL cannot reweight these, so ONLY these feed the
      contamination check (new_segment_focus_share) and the verdict downgrade.
    * `surge_kind="notable_shift"` (v6.9.9) — a LARGE absolute shift
      (share_delta >= min_notable_pp) in a segment that DOES have a baseline
      (e.g. US country 17.5% -> 31.7%). The 5x surge test misses these because a
      big-baseline segment that merely doubles is < 5x. These are named in the
      report but MUST NOT feed contamination — they are reweightable, so calling
      them 'unbaselined' would wrongly suppress a genuine regression.

    Both require material anomaly presence (share >= min_anom_share)."""
    Nn = int((df[label_col] == 0).sum())
    Na = int((df[label_col] == 1).sum())
    if Nn == 0 or Na == 0:
        return []
    hits = []
    for dim in dims:
        if dim not in df:
            continue
        for val, sub in df.groupby(dim, dropna=False):
            c0 = int((sub[label_col] == 0).sum())
            c1 = int((sub[label_col] == 1).sum())
            a_share = c1 / Na * 100
            n_share = c0 / Nn * 100
            if a_share < min_anom_share:
                continue
            unbaselined = (c0 < min_normal_n) or (n_share == 0) or (n_share > 0 and a_share / n_share >= surge_ratio)
            notable = (a_share - n_share) >= min_notable_pp
            if not (unbaselined or notable):
                continue
            p75a = float(sub.loc[sub[label_col] == 1, timer_col].quantile(.75)) if c1 else None
            hits.append({"dim": dim, "segment": str(val),
                         "human_label": _breakdown_label(dim, val),
                         "surge_kind": "unbaselined" if unbaselined else "notable_shift",
                         "normal_share_pct": round(n_share, 2), "anomaly_share_pct": round(a_share, 2),
                         "normal_count": c0, "p75_anomaly": round(p75a, 1) if p75a is not None else None,
                         "share_delta_pp": round(a_share - n_share, 2)})
    hits.sort(key=lambda x: -x["share_delta_pp"])
    return hits[:4]


# v6.9.9: how much of a focus page type's OWN anomaly traffic is a new/surging
# (unbaselined) segment. When a large share is, the DFL cannot reweight it, so
# its heavy load leaks into the focus's "within" and inflates the apparent
# self-regression. NEW_SEG_FOCUS_FLOOR = share of the focus's anomaly traffic a
# new segment must occupy to be treated as contaminating; the focus's normal-
# window share of that segment must also be trivial (genuinely new inside it).
NEW_SEG_FOCUS_FLOOR = 20.0
NEW_SEG_FOCUS_NORMAL_MAX = 3.0


def new_segment_focus_share(seg_df, new_segments, label_col="label"):
    """Given ONE focus page type's rows (`seg_df`) and the sitewide new/surging
    segments from new_segment_probe, return the single new segment that occupies
    the largest share of the focus's ANOMALY traffic, with a `contaminated` flag.
    Cheap: skips entirely when there are no new segments, and reuses the caller's
    already-sliced focus frame (no extra full-df pass).

    v6.9.9: ONLY 'unbaselined' segments count — a 'notable_shift' (a big segment
    that has a baseline and is reweightable, e.g. US doubling) must not be read
    as contamination, or it would wrongly suppress a genuine regression."""
    new_segments = [s for s in (new_segments or []) if s.get("surge_kind") == "unbaselined"]
    if not new_segments:
        return {"contaminated": False, "label": None,
                "focus_anom_share_pct": 0.0, "focus_normal_share_pct": 0.0}
    is_a = seg_df[label_col] == 1
    is_n = seg_df[label_col] == 0
    na, nn = int(is_a.sum()), int(is_n.sum())
    best = {"contaminated": False, "label": None,
            "focus_anom_share_pct": 0.0, "focus_normal_share_pct": 0.0}
    if na == 0:
        return best
    for ns in new_segments:
        dim, seg = ns["dim"], ns["segment"]
        if dim not in seg_df:
            continue
        col = seg_df[dim].astype(str)
        a_share = float((col[is_a] == seg).sum()) / na * 100.0
        n_share = (float((col[is_n] == seg).sum()) / nn * 100.0) if nn else 0.0
        if a_share <= best["focus_anom_share_pct"]:
            continue
        best = {"contaminated": bool(a_share >= NEW_SEG_FOCUS_FLOOR
                                     and n_share < NEW_SEG_FOCUS_NORMAL_MAX),
                "label": ns.get("human_label") or seg,
                "focus_anom_share_pct": round(a_share, 1),
                "focus_normal_share_pct": round(n_share, 1)}
    return best


# ============================ v4 additions ============================
def select_focus_segments(primary_movers, overall_win, dim,
                          min_share_pp=1.0, min_p75_delta=80,
                          min_anom_share=1.5, max_focus=3,
                          min_contribution_ratio=0.15, min_contribution_abs=15.0,
                          other_label="other", contribution_floor=None):
    """v4: return a LIST of problem segments, not one. A segment qualifies if
    EITHER (a) it is slower-than-site AND gained meaningful traffic share, OR
    (b) its own p75 degraded materially while carrying non-trivial traffic.
    Ranked by contribution to the sitewide p75 rise; capped at max_focus with
    the remainder summarized. Fully generic — no segment names referenced.

    v6.9.1 materiality gate: a segment is only kept as a headline focus when its
    contribution to the SITEWIDE p75 rise is material. The lead segment is always
    kept; each further segment must contribute at least `min_contribution_ratio`
    of the lead's contribution AND at least `min_contribution_abs`. This stops a
    tiny segment with a large *internal* p75 jump but negligible sitewide impact
    (e.g. a 2% section that even lost traffic) from being co-headlined next to the
    real driver with no explanation. Sub-threshold segments are summarized under
    additional_segments instead of dropped.

    v6.9.12 (Fix #3): the catch-all `other` bucket (groups beyond top_k) is NOT
    a real page type — it is a grab-bag of many small pages — so it is never
    promoted to a headline focus. A per-page role like "became slower on its
    own" / "a real local regression to investigate directly" is meaningless for
    it, and it was also being described a second time by the other_bucket_watch
    note. Excluding it here removes both the mislabel and the duplication in one
    place; its rise is still surfaced (correctly) via other_bucket_watch, and it
    stays in the coverage residual so low coverage reads honestly."""
    share = {r["segment"]: r for r in primary_movers["share_movers"]}
    perf = {r["segment"]: r for r in primary_movers["perf_movers"]}
    universe = {**perf, **share}     # union of both mover views

    picked = {}
    for seg, r in universe.items():
        if str(seg) == other_label:
            continue                 # catch-all bucket; surfaced via other_bucket_watch
        gained_share = (r["share_delta_pp"] >= min_share_pp and r.get("slow_segment"))
        # v6.9.20 (Gate A): a page is a self-regression focus only if it CONTRIBUTES
        # materially to the sitewide rise — i.e. its own p75 move weighted by its
        # traffic share (small share needs a bigger move). Replaces the flat
        # min_p75_delta so a big internal jump on a tiny page no longer headlines.
        _contrib_ms = (r["share_anomaly_pct"] / 100.0) * max(r["p75_delta_ms"], 0)
        if contribution_floor is not None:
            self_regressed = (_contrib_ms >= contribution_floor
                              and r["share_anomaly_pct"] >= min_anom_share)
        else:
            self_regressed = (r["p75_delta_ms"] >= min_p75_delta
                              and r["share_anomaly_pct"] >= min_anom_share)
        if gained_share or self_regressed:
            # contribution proxy to sitewide p75 rise: share-growth pull + own worsening
            contrib = (max(r["share_delta_pp"], 0) / 100.0) * r["p75_normal"] \
                      + (r["share_anomaly_pct"] / 100.0) * max(r["p75_delta_ms"], 0)
            picked[seg] = {**r,
                           "gained_share": bool(gained_share),
                           "self_regressed": bool(self_regressed),
                           "contribution_score": round(float(contrib), 1)}
    ranked = sorted(picked.values(), key=lambda x: -x["contribution_score"])

    # materiality gate: keep the lead; a further segment must clear both a
    # relative (fraction of the lead) and an absolute contribution floor.
    material = []
    if ranked:
        lead_score = ranked[0]["contribution_score"]
        floor = max(min_contribution_abs, min_contribution_ratio * lead_score)
        material = [ranked[0]] + [r for r in ranked[1:] if r["contribution_score"] >= floor]
    material_segs = {r["segment"] for r in material}
    immaterial = [r["segment"] for r in ranked if r["segment"] not in material_segs]

    focus_list = material[:max_focus]
    additional_segments = [r["segment"] for r in material[max_focus:]] + immaterial
    return {"focus_list": focus_list,
            "additional_count": len(additional_segments),
            "additional_segments": additional_segments,
            "total_qualified": len(ranked)}


def coverage_check(df, dim, focus_segments, timer_col="timer", label_col="label"):
    """What fraction of the sitewide p75 rise is attributable to the chosen
    focus segments? Removes those segments and re-measures the residual p75
    shift. Low coverage => the story is incomplete (widen top_k / try another
    dimension)."""
    def p75(d, lab):
        return float(d.loc[d[label_col] == lab, timer_col].quantile(.75))
    o0, o1 = p75(df, 0), p75(df, 1)
    overall = o1 - o0
    rest = df[~df[dim].astype(str).isin([str(s) for s in focus_segments])]
    r0, r1 = p75(rest, 0), p75(rest, 1)
    residual = r1 - r0
    explained = overall - residual
    cov = (explained / overall) if abs(overall) > 1e-9 else 0.0
    return {"overall_p75_delta": round(overall, 1),
            "residual_p75_delta": round(residual, 1),
            "explained_p75_delta": round(explained, 1),
            "coverage_ratio": round(float(cov), 2),
            "sufficient": bool(cov >= 0.7)}


def other_bucket_watch(primary_movers, other_label="other", p75_floor=100):
    """Flag when the catch-all 'other' bucket (groups beyond top_k) itself
    shows a material p75 rise — a hidden segment may be the real culprit."""
    for r in primary_movers["perf_movers"] + primary_movers["share_movers"]:
        if r["segment"] == other_label:
            if r["p75_delta_ms"] >= p75_floor:
                return {"flagged": True, "p75_delta_ms": r["p75_delta_ms"],
                        "share_anomaly_pct": r["share_anomaly_pct"],
                        "note": ("The 'other' bucket (page groups beyond the top "
                                 "tracked set) degraded materially; increase top_k "
                                 "to expose the hidden group.")}
            return {"flagged": False}
    return {"flagged": False}


# ================== v6.8: quantile (p75) decomposition ==================
# The mean-based Oaxaca split above relies on E[T] = sum(share_i * mean_i).
# Percentiles are NOT additive, so the same algebra cannot produce a p75 split.
# Instead we build a counterfactual by reweighting (DFL): the normal window's
# within-segment distributions carried at the anomaly window's composition.
#   mix    = p75(counterfactual) - p75(normal)
#   within = p75(anomaly)        - p75(counterfactual)
# The two sum to the headline p75 change exactly, so the report can decompose
# the SAME statistic it leads with.

def weighted_quantile(values, weights, q):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = w > 0
    v, w = v[keep], w[keep]
    if v.size == 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= np.sum(w)
    return float(np.interp(q, cw, v))


def quantile_decomposition(df, dim, q=0.75, timer_col="timer", label_col="label"):
    """Composition vs within-segment split of a quantile change (see note above).
    `common_support_pct` reports how much anomaly traffic sits in segments that
    also exist in the normal window; segments unique to the anomaly window
    cannot be reweighted and are excluded from the counterfactual."""
    if isinstance(dim, (list, tuple)):
        key_all = df[list(dim)].astype(str).agg("|".join, axis=1)
        dim_name = "x".join(dim)
    else:
        key_all, dim_name = df[dim].astype(str), dim
    is_norm = df[label_col] == 0
    sn = key_all[is_norm].value_counts(normalize=True)
    sa = key_all[~is_norm].value_counts(normalize=True)
    w = key_all[is_norm].map(lambda s: (sa.get(s, 0.0) / sn[s]) if s in sn.index else 0.0)
    covered = float(sa.reindex(sn.index.intersection(sa.index)).sum())
    q_n = float(df.loc[is_norm, timer_col].quantile(q))
    q_c = weighted_quantile(df.loc[is_norm, timer_col], w, q)
    q_a = float(df.loc[~is_norm, timer_col].quantile(q))
    return {"dim": dim_name, "stat": f"p{int(q * 100)}",
            "q_normal": round(q_n, 1), "q_counterfactual": round(q_c, 1),
            "q_anomaly": round(q_a, 1),
            "total_delta_ms": round(q_a - q_n, 1),
            "mix_effect_ms": round(q_c - q_n, 1),
            "within_effect_ms": round(q_a - q_c, 1),
            "common_support_pct": round(covered * 100, 1)}


def influx_decomposition(df, dims=("isp", "country"), q=0.75,
                         timer_col="timer", label_col="label"):
    """v6.9.34 (#10a): detect when a metric change is driven by an UNBASELINED
    traffic influx (a new/low-baseline segment flooding the anomaly window) rather
    than a genuine slowdown.

    This is the deliberate COMPLEMENT of quantile_decomposition. That function
    reweights NORMAL rows to the ANOMALY composition, so any segment absent from
    the normal window (the unbaselined influx itself) is EXCLUDED from the
    counterfactual and its effect lands in `within` — which is exactly how a
    datacenter/bot influx got mis-booked as a "genuine slowdown" on 2026-12-15
    (LCP +4,767ms 99% / TBT +894ms 96%). Here we reweight ANOMALY rows to the
    NORMAL composition: a value with ~0 normal share gets weight ~0, so the
    counterfactual is the metric WITH the influx removed, and
    MIX = anomaly - counterfactual = the influx's contribution.

    dims are deliberately the ones where influx appears as NEW segment VALUES
    (isp, country) — NOT origin_flag (a baselined delivery axis; its offload shift
    is a genuine mechanism handled elsewhere, not an influx). Returns the dim with
    the LARGEST mix effect plus `unbaselined_share_pct` (anomaly share whose normal
    share is ~0) so callers can require a GENUINE unbaselined influx and never gate
    on a baselined `notable_shift` (e.g. US share doubling) — see v6.9.9, which
    warns that treating a reweightable baselined segment as contamination wrongly
    suppresses a real regression."""
    is_norm = df[label_col] == 0
    if int(is_norm.sum()) == 0 or int((~is_norm).sum()) == 0:
        return None
    q_n = float(df.loc[is_norm, timer_col].quantile(q))
    q_a = float(df.loc[~is_norm, timer_col].quantile(q))
    d_total = q_a - q_n
    best = None
    for dim in dims:
        if dim not in df.columns:
            continue
        key = df[dim].astype(str)
        cn = key[is_norm].value_counts()
        ca = key[~is_norm].value_counts()
        if ca.empty:
            continue
        Nn, Na = int(is_norm.sum()), int((~is_norm).sum())
        sn = cn / Nn                           # normal share (fraction) per value
        sa = ca / Na                           # anomaly share (fraction) per value
        w = key[~is_norm].map(lambda s: (sn.get(s, 0.0) / sa[s]) if s in sa.index else 0.0)
        q_cf = weighted_quantile(df.loc[~is_norm, timer_col], w, q)
        if q_cf != q_cf:                      # nan: no baselined anomaly rows to reweight onto
            continue
        mix = q_a - q_cf
        # 'surge/unbaselined' VALUES mirror new_segment_probe (min_anom_share=3%,
        # surge_ratio=5x, min_normal_n=150) so the gate keys on the SAME notion of a
        # genuine influx and NEVER on a baselined notable_shift (v6.9.9). A tiny but
        # non-zero baseline (e.g. Amazon.com 0.4%->25.7% = 64x) is still a surge.
        surge = []
        for s in sa.index:
            a_pct = float(sa[s]) * 100.0
            if a_pct < 3.0:
                continue
            c0 = int(cn.get(s, 0)); n_pct = float(sn.get(s, 0.0)) * 100.0
            if (c0 < 150) or (n_pct == 0.0) or (a_pct / n_pct >= 5.0):
                surge.append((s, round(a_pct, 1)))
        surge.sort(key=lambda x: -x[1])
        unbaselined_share = float(sum(a for _, a in surge))     # already a percentage
        rec = {"dim": dim, "q_normal": round(q_n, 1), "q_counterfactual": round(q_cf, 1),
               "q_anomaly": round(q_a, 1), "total_delta_ms": round(d_total, 1),
               "mix_effect_ms": round(mix, 1), "within_effect_ms": round(q_cf - q_n, 1),
               "mix_fraction": round(mix / d_total, 3) if abs(d_total) > 1e-9 else 0.0,
               "unbaselined_share_pct": round(unbaselined_share, 1),
               "unbaselined_top": [s for s, _ in surge[:3]]}
        if best is None or rec["mix_effect_ms"] > best["mix_effect_ms"]:
            best = rec
    return best


# ============================ v6.9.35 (#10b) datacenter / bot influx detector ===========================
_DC_NET_CACHE = None


def load_datacenter_networks():
    """v6.9.35 (#10b): load the hosting/datacenter network-NAME fragments from the
    config FILE (decision c: maintainable list, not a code constant). The mPulse
    'isp' field is a network NAME, so matching is a case-insensitive substring test.
    Resolution order: $DATACENTER_NETWORKS_FILE, the file beside this module, the
    deployed path, then a repo-relative path. Missing/invalid file -> [] (the
    detector then simply finds no match; advisory, never fatal)."""
    global _DC_NET_CACHE
    if _DC_NET_CACHE is not None:
        return _DC_NET_CACHE
    candidates = []
    env = os.environ.get("DATACENTER_NETWORKS_FILE")
    if env:
        candidates.append(Path(env))
    try:
        candidates.append(Path(__file__).resolve().parent / "datacenter_networks.json")
    except NameError:                                  # __file__ undefined (e.g. notebook)
        pass
    candidates += [Path("/opt/perf-analytics/scripts/perf_analytics_v6/datacenter_networks.json"),
                   Path("scripts/perf_analytics_v6/datacenter_networks.json"),
                   Path("datacenter_networks.json")]
    nets = []
    for p in candidates:
        try:
            if p and p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                nets = [str(x).strip().lower() for x in (data.get("networks") or [])
                        if str(x).strip() and not str(x).startswith("_")]
                if nets:
                    break
        except Exception:
            continue
    _DC_NET_CACHE = nets
    return nets


def detect_datacenter_influx(df, influx, label_col="label"):
    """v6.9.35 (#10b): advisory enrichment for an #10a unbaselined influx. Checks
    whether the SURGING segments are known hosting/datacenter networks and gathers
    the corroborating non-human signature (Corporate connection, near-zero RTT,
    Linux desktop, paid-media) among the anomaly-window rows. It NEVER changes the
    verdict or any number — it only lets the report present a STRONGER hypothesis
    ('likely non-human / datacenter traffic') and name the networks to verify or
    exclude. A datacenter ISP can still be a legitimate corporate/VPN user, so the
    finding is always framed as a hypothesis, not a fact (user decision A)."""
    if not influx or df is None or label_col not in getattr(df, "columns", []):
        return None
    nets = load_datacenter_networks()
    top = [str(s) for s in (influx.get("unbaselined_top") or [])]
    matched = []
    if influx.get("dim") == "isp" and nets:
        for name in top:
            low = name.lower()
            if any(frag in low for frag in nets):
                matched.append(name)
    is_a = df[label_col] == 1
    na = int(is_a.sum())
    sig = {}
    if na:
        sub = df.loc[is_a]

        def _share(col, pred):
            if col not in sub:
                return None
            return round(float(pred(sub[col]).sum()) / na * 100.0, 1)
        sig["corporate_conn_pct"] = _share("connectiontype", lambda s: s.astype(str) == "Corporate")
        sig["near_zero_rtt_pct"] = _share("rtt", lambda s: pd.to_numeric(s, errors="coerce").fillna(1) <= 0)
        if "os" in sub and "deviceType" in sub:
            sig["linux_desktop_pct"] = round(float(((sub["os"].astype(str) == "Linux") &
                                                    (sub["deviceType"].astype(str) == "Desktop")).sum()) / na * 100.0, 1)
        sig["paidmedia_pct"] = _share("paidmedia", lambda s: s.astype(str).isin(["True", "true", "1"]))
    return {"is_datacenter": bool(matched), "matched_networks": matched[:4], "signals": sig}


def effect_materiality(decomp, abs_floor_ms=50, rel_floor=0.20):
    """An effect counts toward the verdict only if it is both absolutely and
    relatively meaningful, so trivial residuals do not flip the storyline."""
    total = abs(decomp.get("total_delta_ms") or 0.0)
    def _material(v):
        return abs(v) >= abs_floor_ms and (total == 0 or abs(v) / total >= rel_floor)
    mix, within = decomp.get("mix_effect_ms", 0.0), decomp.get("within_effect_ms", 0.0)
    return {"mix_material": bool(_material(mix) and mix > 0),
            "within_material": bool(_material(within) and within > 0),
            "mix_effect_ms": mix, "within_effect_ms": within}



# ========================================================================
# Cell 2b — Per-metric configuration profiles (LCP / FCP / TBT / Waiting time)
"""Per-metric configuration profiles.

The pipeline was originally tuned for LCP. Different timers have different units,
scales, "good/poor" thresholds, and artifact ranges, so a single set of
constants misclassifies them. Each profile carries everything the pipeline
reads per-metric; unknown metrics fall back to a generic profile.

Thresholds follow the standard web-performance bands (good / needs-improvement /
poor). LCP/FCP/TTFB are documented Core-Web-Vitals-family cutoffs; TBT uses the
common Lighthouse lab bands. "Waiting time" is treated as TTFB (server/network
wait) unless overridden.
"""

# name aliases -> canonical profile key
METRIC_ALIASES = {
    "largestcontentfulpaint": "lcp", "lcp": "lcp",
    "firstcontentfulpaint": "fcp", "fcp": "fcp",
    "totalblockingtime": "tbt", "tbt": "tbt",
    "waitingtime": "ttfb", "waiting_time": "ttfb", "waiting": "ttfb",
    "timetofirstbyte": "ttfb", "ttfb": "ttfb",
}

METRIC_PROFILES = {
    "lcp": {
        "display_name": "Largest Contentful Paint",
        "resource_focus": ["bodysize", "transferbyte", "requestcount"],
        "abbrev": "LCP", "unit": "ms", "unit_kind": "duration",
        "good_ms": 2500, "poor_ms": 4000,
        "artifact_ms": 60_000,          # background-tab beacons
        "severity_floor_ms": 400,       # v6.9.19: raised (was 100) — min sitewide p75 delta worth reporting
        "effect_floor_ms": 200,         # v6.9.19: min mix/within effect to be "material" (~0.5x severity)
        "higher_is_worse": True,
        "hero_element": True,           # LCP has a hero element -> preload advice fits
        "delivery_relevant": True,      # TTFB/origin latency is part of LCP
    },
    "fcp": {
        "display_name": "First Contentful Paint",
        "resource_focus": ["bodysize", "transferbyte", "requestcount"],
        "abbrev": "FCP", "unit": "ms", "unit_kind": "duration",
        "good_ms": 1800, "poor_ms": 3000,
        "artifact_ms": 60_000,
        "severity_floor_ms": 200,       # v6.9.19: raised (was 80)
        "effect_floor_ms": 100,         # v6.9.19: was 40 (~0.5x severity)
        "higher_is_worse": True,
        "hero_element": False,
        "delivery_relevant": True,      # TTFB/origin latency is part of FCP
    },
    "tbt": {
        "display_name": "Total Blocking Time",
        "resource_focus": ["bodysize", "transferbyte", "requestcount"],
        "abbrev": "TBT", "unit": "ms", "unit_kind": "duration",
        "good_ms": 200, "poor_ms": 600,
        "artifact_ms": 30_000,          # blocking time can't plausibly be minutes
        "severity_floor_ms": 100,       # v6.9.19: raised (was 40)
        "effect_floor_ms": 50,          # v6.9.19: was 25 (~0.5x severity)
        "higher_is_worse": True,
        "hero_element": False,          # JS-bound: preload/hero advice does NOT fit
        "delivery_relevant": False,     # main-thread/JS metric: CDN/origin latency is NOT a driver
    },
    "ttfb": {
        "display_name": "Waiting Time (Time to First Byte)",
        "resource_focus": [],
        "abbrev": "TTFB", "unit": "ms", "unit_kind": "duration",
        "good_ms": 800, "poor_ms": 1800,
        "artifact_ms": 60_000,
        "severity_floor_ms": 100,       # v6.9.19: raised (was 50)
        "effect_floor_ms": 50,          # v6.9.19: was 30
        "higher_is_worse": True,
        "hero_element": False,          # server/network-bound: origin/CDN advice fits
        "delivery_first": True,         # TTFB regressions point at delivery, not content
        "delivery_relevant": True,      # TTFB IS the delivery metric
    },
    "_generic": {
        "display_name": "Timer", "abbrev": "TIMER", "unit": "ms",
        "resource_focus": [],
        "unit_kind": "duration", "good_ms": None, "poor_ms": None,
        "artifact_ms": 60_000, "severity_floor_ms": 100, "effect_floor_ms": 50,
        "higher_is_worse": True, "hero_element": False,
        "delivery_relevant": True,      # unknown metric: keep delivery in scope (safe default)
    },
}


def resolve_metric_profile(metric_name):
    key = METRIC_ALIASES.get(str(metric_name).strip().lower(), "_generic")
    prof = dict(METRIC_PROFILES[key])
    prof["profile_key"] = key
    prof["raw_name"] = metric_name
    return prof


def rate_value(profile, value_ms):
    """good / needs-improvement / poor for a p75 value, per the profile bands."""
    g, p = profile.get("good_ms"), profile.get("poor_ms")
    if g is None or p is None or value_ms is None:
        return None
    if value_ms <= g:
        return "good"
    if value_ms <= p:
        return "needs-improvement"
    return "poor"



# ========================================================================
# Cell 3 — Model modules (evidence generators)
"""Model layer for the anomaly report pipeline.

Two models with distinct, honest roles:
1. Window classifier (context features only, NO timer, NO delivery metrics):
   answers "did the traffic composition change?" — gated by holdout AUC.
   Its SHAP output is labeled as a *composition fingerprint*, never as a
   performance cause.
2. Timer regressor on log1p(timer) (context + delivery metrics):
   answers "what drives LCP?" — the per-feature difference in mean SHAP
   between windows attributes the predicted LCP shift to features.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

MAX_CAT_CARDINALITY = 20      # top-N categories kept per column, rest folded
SHAP_SAMPLE = 15_000          # rows sampled per window for SHAP


def build_features(df, categorical_cols, numeric_cols):
    """One-hot with cardinality capping. drop_first=False so every category
    is interpretable on its own (no hidden baseline)."""
    X = pd.DataFrame(index=df.index)
    for c in numeric_cols:
        if c in df:
            X[c] = pd.to_numeric(df[c], errors="coerce")
    cats = pd.DataFrame(index=df.index)
    for c in categorical_cols:
        if c not in df:
            continue
        s = df[c].astype(str).fillna("unknown")
        top = s.value_counts().head(MAX_CAT_CARDINALITY).index
        cats[c] = s.where(s.isin(top), "other")
    if len(cats.columns):
        X = pd.concat([X, pd.get_dummies(cats, drop_first=False)], axis=1)
    return X


def window_classifier_fingerprint(df, categorical_cols, label_col="label",
                                  auc_gate=0.60, seed=42):
    """Train label(window) classifier on context features only.
    Returns AUC and, if the gate passes, the top composition-shift features."""
    X = build_features(df, categorical_cols, numeric_cols=[])
    y = df[label_col].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=seed)
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                            eval_metric="logloss", n_jobs=4,
                            random_state=seed)
    clf.fit(Xtr, ytr)
    auc = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    result = {"holdout_auc": round(auc, 3), "gate_passed": auc >= auc_gate,
              "fingerprint": []}
    if auc < auc_gate:
        result["note"] = ("Traffic composition of the two windows is nearly "
                          "indistinguishable; composition fingerprint skipped.")
        return result
    idx = np.random.default_rng(seed).choice(
        len(Xte), min(SHAP_SAMPLE, len(Xte)), replace=False)
    sv = shap.TreeExplainer(clf).shap_values(Xte.iloc[idx])
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    for feat, val in imp.sort_values(ascending=False).head(8).items():
        on_share_normal = float(X.loc[y == 0, feat].mean()) * 100
        on_share_anom = float(X.loc[y == 1, feat].mean()) * 100
        result["fingerprint"].append({
            "feature": feat, "mean_abs_shap": round(float(val), 4),
            "share_normal_pct": round(on_share_normal, 2),
            "share_anomaly_pct": round(on_share_anom, 2),
            "share_delta_pp": round(on_share_anom - on_share_normal, 2)})
    return result


def timer_regressor_drivers(df, categorical_cols, numeric_cols,
                            timer_col="timer", label_col="label",
                            artifact_ms=60_000, seed=42, top=10):
    """Regress log1p(timer) on context + delivery features; attribute the
    window-to-window predicted shift via the per-feature mean-SHAP delta.
    Artifact beacons (timer > artifact_ms) are excluded from training so the
    model explains typical user experience rather than background tabs."""
    d = df[df[timer_col] <= artifact_ms].copy()
    X = build_features(d, categorical_cols, numeric_cols)
    y = np.log1p(d[timer_col].astype(float))
    reg = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08,
                           n_jobs=4, random_state=seed)
    reg.fit(X, y)
    r2 = float(reg.score(X, y))

    rng = np.random.default_rng(seed)
    parts = []
    for lab in (0, 1):
        pos = np.flatnonzero((d[label_col] == lab).to_numpy())
        parts.append(rng.choice(pos, min(SHAP_SAMPLE, len(pos)), replace=False))
    idx = np.concatenate(parts)
    Xs = X.iloc[idx]
    labs = d[label_col].to_numpy()[idx]
    sv = shap.TreeExplainer(reg).shap_values(Xs)

    mean_normal = sv[labs == 0].mean(0)
    mean_anom = sv[labs == 1].mean(0)
    delta = mean_anom - mean_normal          # log-space contribution shift
    order = np.argsort(-np.abs(delta))[:top]
    drivers = []
    for i in order:
        feat = X.columns[i]
        drivers.append({
            "feature": feat,
            "shap_delta_log": round(float(delta[i]), 4),
            "direction": "worsening" if delta[i] > 0 else "improving",
            "value_median_normal": round(float(
                pd.to_numeric(Xs.loc[labs == 0, feat], errors="coerce").median()), 2),
            "value_median_anomaly": round(float(
                pd.to_numeric(Xs.loc[labs == 1, feat], errors="coerce").median()), 2),
        })
    pred_shift_pct = round(float(np.exp(sv[labs == 1].sum(1).mean()
                                        - sv[labs == 0].sum(1).mean()) - 1) * 100, 2)
    return {"train_r2": round(r2, 3),
            "predicted_shift_pct": pred_shift_pct,
            "drivers": drivers}



# ========================================================================
# Cell 4 — Findings, verdict, validation layer, email HTML (v6.8)
"""Findings assembly, verdict selection, LLM verbalization and validation."""
import json
import re
import re as _re
import numpy as np


# ------------------------------------------------------------- humanization
def humanize_feature(feat, overrides=None):
    """Generic feature-name -> customer-readable phrase. Works for any
    one-hot 'col_value' name without dataset-specific hardcoding."""
    overrides = overrides or {}
    if feat in overrides:
        return overrides[feat]
    generic = {
        "page_group": "the '{v}' page type",
        "country": "traffic from region '{v}'",
        "isp": "users on network provider '{v}'",
        "connectiontype": "'{v}' network connections",
        "deviceType": "'{v}' devices",
        "os": "'{v}' devices",
        "browser": "'{v}' browser sessions",
        "protocol": "connections over '{v}'",
        "landingpage": "session-entry page views" ,
        "referrer_present": "visits arriving without a referrer",
        "paidmedia": "paid-media traffic",
        "origin_flag": "requests served via origin",
    }
    numeric = {
        "cacherate": "browser cache hit rate",
        "cdncacherate": "CDN cache hit rate",
        "transferbyte": "bytes transferred over the network",
        "bodysize": "total page weight",
        "requestcount": "number of page requests",
        "origintime": "origin response time",
        "edgetime": "edge response time",
        "rtt": "network round-trip time",
        "deviceMemory": "device memory",
    }
    if feat in numeric:
        return numeric[feat]
    for col, tpl in generic.items():
        if feat.startswith(col + "_"):
            return tpl.format(v=feat[len(col) + 1:])
        if feat == col:
            return tpl.format(v="")
    return feat.replace("_", " ")


# --------------------------------------------------------- verdict selection
def select_verdict(severity, decomp_primary, localization, behavior,
                   delivery, outliers, within_flags=None,
                   focus_selection=None, coverage=None, materiality=None,
                   delivery_relevant=True):
    """Rule-based story selection. v6.8: the mix/within split now comes from the
    p75 decomposition (same statistic as the headline), and an effect counts
    only when it is materially large, so both effects can be reported when both
    are real instead of forcing a single winner."""
    art_norm=outliers["windows"]["normal"]["mean_inflation_ms"]
    art_anom=outliers["windows"]["anomaly"]["mean_inflation_ms"]
    outlier_note=(art_norm>100 or art_anom>100)
    focus_list=(focus_selection or {}).get("focus_list", [])
    n_focus=len(focus_list)
    multi=n_focus>=2
    low_cov=bool(coverage and not coverage.get("sufficient"))

    if severity == "improved":
        # v6.9.6: dedicated IMPROVED verdict — the overall metric got BETTER.
        s=("The overall p75 improved in the anomaly window (it fell). This is a "
           "traffic-composition effect — lighter page types grew their share while "
           "slower ones shrank — so it may reverse when the traffic mix normalizes. "
           "No action is needed for the overall metric.")
        return "improved", s

    if severity in ("none","info"):
        s=("No meaningful page-load degradation was found between the two windows.")
        if outlier_note:
            s+=(" A small number of extreme-duration beacons inflate the average; "
                "percentile-based views are recommended.")
        return "no_action", s

    # v6.9.11: delivery drives the verdict ONLY for delivery-sensitive metrics.
    # TBT is main-thread/JS — CDN/origin latency is not a mechanism for it, so a
    # degraded delivery layer must not force a 'delivery_regression' verdict (and
    # a "investigate CDN/origin" recommendation) on a TBT anomaly.
    if delivery["verdict"]=="degraded" and delivery_relevant:
        return "delivery_regression", (
            "Delivery-layer metrics degraded in the anomaly window; CDN or origin "
            "behavior should be investigated first.")

    m = materiality or {}
    mix_material = bool(m.get("mix_material"))
    within_material = bool(m.get("within_material",
                                 within_flags and within_flags.get("within_regression")))

    if multi:
        s=(f"The slowdown spans {n_focus} page types rather than one. ")
        # v6.9.4: "slowed on its own" now means the composition-controlled genuine
        # regression, not a raw per-section p75 rise driven by an internal mix shift.
        any_self=any(r.get("genuine_regression") for r in focus_list)
        any_share=any(r.get("gained_share") for r in focus_list)
        # A per-section p75 rise only becomes the headline story when the
        # aggregate within-segment effect is material; otherwise the composition
        # shift is the real driver and the verdict must not contradict the
        # decomposition printed alongside it.
        regression_story = bool(any_self and within_material)
        # Describe what actually happened per role — a co-focus can slow on its
        # own WITHOUT gaining share, so never blanket-claim they all grew share.
        if any_share and any_self:
            s+=("Some grew their share of slower traffic while others slowed on their "
                "own even as their share fell; each is listed with its own evidence.")
        elif any_share:
            s+=("The slower page types grew their share of traffic while the rest of the "
                "site held steady.")
        else:
            s+=("These page types slowed on their own in the anomaly window even without "
                "gaining traffic share.")
        code="multi_segment_regression" if regression_story else "multi_segment_mix_shift"
    elif mix_material and within_material:
        code="mix_shift_with_local_regression"
        # v6.9.32: the sitewide within-effect being material does NOT mean the
        # share-growing FOCUS page slowed on its own — on a main-thread (TBT) rise the
        # genuine self-slowdown often sits in a DEVICE/REGION segment while the focus
        # page only grew its share. Welding both into one "that section ... slower on
        # its own" contradicted the body (which says the page did not slow). Only claim
        # the page self-slowed when focus_regression_split confirmed it; otherwise
        # attribute the within-effect to a specific segment (named in What Changed).
        _focus0 = (focus_list[0] if focus_list else {}) or {}
        if _focus0.get("genuine_regression"):
            s=("The slowdown has two compounding causes: a slower page type grew its "
               "share of traffic AND that section became genuinely slower on its own in "
               "the anomaly window.")
        else:
            s=("The slowdown has two compounding causes: a slower page type grew its share "
               "of traffic AND a specific segment became genuinely slower on its own in the "
               "anomaly window (named in What Changed).")
        if behavior.get("new_visitor_influx"):
            s+=(" The incoming traffic shows a new-visitor pattern (more session "
                "entries, fewer referrers, colder browser caches), consistent with a "
                "campaign or event launch.")
    elif mix_material:
        code="traffic_mix_shift"
        s=("The slowdown is a traffic-composition effect: a slower page type grew "
           "its share of traffic while the rest of the site held steady or improved.")
        if behavior.get("new_visitor_influx"):
            s+=(" The incoming traffic shows a new-visitor pattern (more session "
                "entries, fewer referrers, colder browser caches), consistent with a "
                "campaign or event launch.")
    elif within_material:
        code="segment_regression"
        s=("Specific segments became genuinely slower in the anomaly window; the "
           "change is not explained by traffic composition.")
    else:
        code="traffic_mix_shift_broad"
        # v6.9.30 (#5): this branch is chosen because the change is diffuse at the
        # PAGE-TYPE dimension (no single section or composition effect localises it).
        # The old wording "spread thinly across segments" over-generalised to ALL
        # segment dimensions, so it collided with a body line that names a concentrated
        # device/country segment (segment_self_regressions). Scope the claim to what
        # this branch actually measured — page types — so the two no longer contradict.
        s=("The change is spread thinly across many page types, with no single page type "
           "or composition effect dominating.")

    if low_cov:
        # v6.9.11: number-free (the coverage fact carries the exact ms split). A
        # bare "62% of the p75 change" here trips number-binding ('62' used with
        # 'p75') — it surfaced once Fix A let TBT reach this branch instead of
        # returning early on a delivery_regression verdict.
        s+=(" Note: at the page-type level the identified sections localise only part of the "
            "p75 change; the rest is a broad shift spread across many smaller page types, not "
            "a single missing section.")
    return code, s


# ------------------------------------------------------- findings container
def collect_numbers(obj, acc=None):
    if acc is None:
        acc = set()
    if isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_numbers(v, acc)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        acc.add(round(float(obj), 2))
    return acc


def validate_report_numbers(report_text, allowed, small_int_max=15):
    """Every number in the report must exist in the findings (or be a small
    structural integer). Returns the list of unauthorized numbers."""
    bad = []
    for m in re.finditer(NUMBER_RE, report_text):
        raw = m.group(0).replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        if v <= small_int_max and v == int(v):
            continue
        cands = {round(v, 2), round(v, 1), float(int(v))}
        if not any(c in allowed for c in cands):
            # tolerate values that round-trip to an allowed number
            if not any(abs(c - a) <= 0.51 for a in allowed for c in [v]):
                bad.append(m.group(0))
    return sorted(set(bad))


# ------------------------------------------------------------ LLM prompting
def build_llm_prompt(findings_json_text):
    return f"""You are a website performance analyst writing for a business customer.

Your ONLY source of truth is the FINDINGS JSON below. Verbalize it; do not analyze.

Strict rules:
- English only.
- Use ONLY numbers that literally appear in the FINDINGS JSON. Never compute,
  convert, or invent numbers. If unsure, omit the number.
- To refer to any page type, write its token EXACTLY as given in
  findings (e.g. the "token" field, like \u27e6PG:unpacked\u27e7). Do NOT
  rewrite, translate, or expand tokens; copy them verbatim. A later step
  turns each token into a readable name and an example URL.
- CAUSE vs SYMPTOM: items under findings.performance_drivers are candidate
  drivers. Items under findings.associated_symptoms (e.g. browser cache hit
  rate, transferred bytes, session-entry share) are INDICATORS of a traffic
  change, NOT causes. Never call a symptom a "driver", "cause", or "root
  cause". Describe symptoms as evidence of who is visiting, not as reasons
  the site got slower.
- No machine-learning jargon (no SHAP, model, classifier, feature, one-hot).
- Follow the verdict: the report storyline must match findings.verdict.sentence.
- If findings.delivery.verdict is "clean", explicitly reassure the customer
  that CDN and origin infrastructure show no regression.

Output format (Markdown, exactly these sections):
## Executive Summary
(2-3 sentences: the transition sentence in your own words, then the verdict.)
## What Changed
(List EVERY page type in findings.segments.focus_list, each with its token
and its own share/p75 change and role. If findings.coverage.sufficient is
false, state plainly that the listed sections do not fully explain the change.
Present behavior items as audience indicators, never as causes.)
## What Did Not Change
(Delivery-layer health; segments that stayed stable or improved.)
## Recommended Actions
(3-4 practical actions matched to the verdict code.)
## Monitoring Notes
(1-2 sentences on what to watch next.)

FINDINGS JSON:
{findings_json_text}
"""


# ------------------------------------------------------- deterministic fall-back
def render_fallback_report(f):
    """Deterministic report. v4: iterates over ALL focus segments and adds a
    coverage note when the identified sections don't fully explain the change."""
    from_token=f.get("_token_fn", lambda s: f"the '{s}' page type")
    h,v=f["headline"], f["verdict"]
    lines=["## Executive Summary", h["transition_sentence"], v["sentence"], ""]
    lines.append("## What Changed")
    # v6.9.26 (#1): mirror build_section_facts — under a no_action verdict the sitewide
    # change was below the actionable threshold, so frame the movers below as monitoring
    # items, not a confirmed regression.
    if (f.get("verdict") or {}).get("code") == "no_action":
        lines.append("The sitewide change did not reach the actionable threshold for this metric, so "
                     "the verdict is no action; the items below are the largest movers in the window, "
                     "shown for monitoring rather than as a confirmed regression.")
    # v6.9.34 (#10a): on an unbaselined-influx reclassify, LEAD with the honest
    # composition split and SUPPRESS the per-page "became slower on its own" lines +
    # delivery evidence — the whole change is a composition artifact (mirror of the
    # LLM-path suppression in build_section_facts), so welding a self-slowdown or a
    # CDN/origin line onto it would recreate the contradiction.
    _influx_reclass = (((f.get("primary_cause") or {}).get("layer")) == "influx")
    _ix = f.get("influx") or {}
    if _influx_reclass and _ix:
        _dw = {"isp": "network", "country": "region"}.get(_ix["dim"], _ix["dim"])
        _itop = ", ".join((_ix.get("unbaselined_top") or [])[:3]) or "new segments"
        lines.append(
            f"- Most of the change is a traffic-composition shift at the {_dw} level: reweighting the "
            f"anomaly window to the normal {_dw} mix brings the metric back to {fmt_ms(_ix['q_counterfactual'])} "
            f"(from {fmt_ms(_ix['q_anomaly'])}). Of the {fmt_ms(_ix['total_delta_ms'])} change, "
            f"{fmt_ms(_ix['mix_effect_ms'])} is this surge of new / low-baseline {_dw} traffic (led by "
            f"{_itop}) and only {fmt_ms(_ix['within_effect_ms'])} is a genuine slowdown at the normal mix.")
        _dc = _ix.get("datacenter") or {}
        if _dc.get("is_datacenter"):
            _mn = ", ".join(_dc.get("matched_networks") or []) or "the surging networks"
            lines.append(
                f"- The surging networks ({_mn}) are known hosting / datacenter providers, which strongly "
                f"suggests non-human traffic (bots, scrapers, synthetic monitoring, or paid-ad clicks). "
                f"Verify the source and consider excluding these networks from the metric and alert; a "
                f"datacenter network can still carry legitimate corporate/VPN users, so confirm before filtering.")
        else:
            lines.append(
                "- A large low-baseline influx from hosting / datacenter networks is often non-human (bots, "
                "scrapers, synthetic monitoring, or paid-ad clicks); verify the source before treating it as a "
                "site regression.")
    focus_list = [] if _influx_reclass else (f["segments"].get("focus_list") or [])
    if focus_list:
        for r in focus_list:
            tok=from_token(r["segment"])
            bits=[f"traffic share {fmt_pct(r['share_normal_pct'])} to {fmt_pct(r['share_anomaly_pct'])}",
                  f"p75 {fmt_ms(r['p75_normal'])} to {fmt_ms(r['p75_anomaly'])}"]
            role=("gained share and slowed on its own" if r.get("gained_share") and r.get("self_regressed")
                  else "grew its share of traffic" if r.get("gained_share")
                  else "became slower on its own")
            # v6.9.13: when this page slowed on its own and its origin share rose
            # >= 5pp, show that page's offload move right on its focus line.
            _os = r.get("origin_share")
            if r.get("self_regressed") and _os and _os["delta"] >= 5:
                bits.append(f"origin share {fmt_pct(_os['normal'])} → {fmt_pct(_os['anomaly'])} "
                            f"({_os['delta']:+g}pp)")
            lines.append(f"- {tok} ({role}): " + "; ".join(bits))
        extra=f["segments"].get("additional_count", 0)
        if extra:
            lines.append(f"- Plus {extra} more page type(s) with smaller contributions.")
    elif not _influx_reclass:
        # v6.9.12 (Fix #3): skip the catch-all 'other' bucket here too — when no
        # real page type qualifies as focus, don't list 'other' as a pseudo-page;
        # its rise is covered by the other_watch note below.
        for mv in [m for m in f["segments"]["primary_share_movers"] if str(m["segment"]) != "other"][:3]:
            lines.append(f"- {from_token(mv['segment'])}: traffic share "
                         f"{fmt_pct(mv['share_normal_pct'])} to {fmt_pct(mv['share_anomaly_pct'])}; "
                         f"p75 {fmt_ms(mv['p75_normal'])} to {fmt_ms(mv['p75_anomaly'])}")
    # v6.9.13: for a delivery_regression, print the CDN/origin numbers (origin/edge
    # time, offload) that drove the verdict — same evidence block as the LLM path.
    # v6.9.34 (#10a): suppressed on an influx reclassify (delivery is not the cause).
    _dev = None if _influx_reclass else delivery_evidence_line(f)
    if _dev:
        lines.append(f"- {_dev}")
    b=f.get("behavior", {})
    if b.get("new_visitor_influx"):
        # v6.9.28 (#3): show only the sub-indicators that point TOWARD first-time
        # visitors (session-entry rising, cache rate falling). The flag can fire on
        # 2 of 3 signals while the cache ROSE, so listing a rising cache under a
        # "new visitors" label contradicts the label. Keep it direction-honest.
        _bn, _ba = b.get("normal") or {}, b.get("anomaly") or {}
        _bits = []
        _lsn, _lsa = _bn.get("landing_share_pct"), _ba.get("landing_share_pct")
        if _lsn is not None and _lsa is not None and _lsa - _lsn > 0:
            _bits.append(f"session-entry share rose {fmt_pct(_lsn)} to {fmt_pct(_lsa)}")
        _crn, _cra = _bn.get("client_cacherate_median"), _ba.get("client_cacherate_median")
        if _crn is not None and _cra is not None and _cra < _crn:
            _bits.append(f"browser cache hit rate median fell {fmt_pct(_crn)} to {fmt_pct(_cra)}")
        if _bits:
            lines.append("- Audience indicator (more first-time visitors, not a cause): " + ", ".join(_bits))
        else:
            lines.append("- Audience indicator (more first-time visitors, not a cause): referred-traffic "
                         "share fell in the anomaly window.")
    cov=f.get("coverage")
    if cov and not cov.get("sufficient"):
        lines.append(f"- Coverage note: at the page-type level the sections above localise "
                     f"{int(round(cov['coverage_ratio']*100))}% of the p75 change "
                     f"({fmt_ms(cov['explained_p75_delta'])} of {fmt_ms(cov['overall_p75_delta'])}); "
                     f"the rest is broadly distributed across smaller page types, not a single "
                     f"missing section.")
    ob=f.get("other_watch")
    if ob and ob.get("flagged"):
        lines.append(f"- The catch-all 'other' bucket also degraded "
                     f"(p75 +{fmt_ms(ob['p75_delta_ms'])}); a page type beyond the tracked "
                     f"set may be involved.")
    lines.append("")
    lines.append("## What Did Not Change")
    _wdnc_start = len(lines)
    _deliv = f.get("delivery") or {}
    _has_cdn = "cdncacherate" in (_deliv.get("metrics") or {})
    if _deliv.get("verdict")=="clean":
        lines.append("- CDN and origin delivery metrics show no regression.")
        if _has_cdn:
            lines.append("- The CDN cache hit rate here is derived from client beacons and "
                         "may differ from the actual cache hit rate reported by the CDN; "
                         "use it for reference only.")
    # v6.9.14: localization is None whenever there is no focus segment (an
    # improved verdict, or a within-regression that no single page type localises)
    # — a legitimate state, so `.get(..., {})` is not enough (the key is present
    # and None). Guard with `or {}`. Also collapse the equal-endpoint case to a
    # single value so it never reads as "moved from X to X".
    _loc=f.get("localization") or {}
    if _loc.get("localized"):
        ex=_loc["excluded_p75"]
        _x0,_x1=fmt_ms(ex[0]),fmt_ms(ex[1])
        if _x0==_x1:
            lines.append(f"- Excluding the focus section(s), sitewide p75 held steady at {_x0}.")
        else:
            lines.append(f"- Excluding the focus section(s), sitewide p75 moved from {_x0} to {_x1}.")
    # v6.9.12 (Fix #1): the deterministic fallback builds this section on its own,
    # so it needs the same never-empty guard as build_section_facts.
    if len(lines) == _wdnc_start:
        _cov = f.get("coverage") or {}
        _broad = _cov.get("coverage_ratio") is not None and not _cov.get("sufficient")
        # v6.9.14 (P3): mirror build_section_facts — no "spared no specific area"
        # when genuine per-page regressions are named.
        _genuine_focus = any(r.get("genuine_regression")
                             for r in (f.get("segments", {}).get("focus_list") or []))
        # v6.9.26 (#1): under a no_action verdict the fallback must not assert a delivery
        # regression; state the no-confirmation fact, which belongs in What Did Not Change.
        if (f.get("verdict") or {}).get("code") == "no_action":
            lines.append("- The sitewide change stayed below the actionable threshold, so no layer was "
                         "confirmed as a regression in this window.")
        elif _deliv.get("verdict") == "degraded" and bool(f.get("delivery_relevant", True)):
            if _genuine_focus:
                lines.append("- No specific area was spared: the delivery layer (CDN/origin) slowed "
                             "broadly, and the named page types slowed further on their own on top of that.")
            else:
                lines.append("- This regression sits in the delivery layer (CDN/origin), which affects "
                             "page types broadly rather than sparing a specific area.")
        elif _broad:
            lines.append("- The change is broadly distributed across many small page types rather than "
                         "confined to a few, so there is no distinct unaffected area to call out.")
        else:
            lines.append("- The remaining movement is spread thinly across smaller page types, with no "
                         "distinct unaffected area to highlight.")
    lines.append("")
    lines.append("## Recommended Actions")
    actions={
        "traffic_mix_shift":[
            "Pre-optimize the growing page type's largest visual element (preload, right-sized images) for first-time mobile visitors.",
            "Apply adaptive image/video delivery for cellular connections in the growing regions.",
            "Split alerting by page group and region during campaign periods to avoid composition-driven alerts."],
        "mix_shift_with_local_regression":[
            "Investigate the growing section's own slowdown: compare the LCP element and resource waterfall between the two windows.",
            "Pre-optimize that section's hero image/video (preload, right-sized, adaptive for cellular) for cold-cache first-time visitors.",
            "Verify no recent release or third-party tag change landed on that page type in the anomaly window.",
            "Split alerting by page group and region so the composition shift and the local regression are tracked separately."],
        "multi_segment_mix_shift":[
            "Address each listed section's traffic growth: right-size and preload its main visual element for new mobile visitors.",
            "Prioritize the sections by their contribution score shown above.",
            "Split alerting by page group so simultaneous composition shifts are visible individually."],
        "multi_segment_regression":[
            "Treat each listed section as a separate regression: compare LCP element and resource waterfalls per section between windows.",
            "Check for a shared root cause across the affected sections (common template, shared third-party tag, platform release).",
            "Prioritize remediation by the contribution score shown above.",
            "Split alerting by page group so concurrent regressions are not averaged away."],
        "traffic_mix_shift_broad":[
            "Review campaign traffic routing and landing-page weight across the growing segments.",
            "Split alerting by page group and region."],
        "delivery_regression":[
            "Investigate CDN cache hit rate and origin response times for the anomaly window.",
            "Check recent configuration or deployment changes on the delivery path."],
        "segment_regression":[
            "Debug the slowed segments individually (page weight, third-party tags, recent releases).",
            "Compare resource waterfalls between windows for the affected segments."],
        "unbaselined_influx":[
            "Verify the new/surging traffic source before treating this as a site regression: a large low-baseline influx from hosting/datacenter networks is often non-human (bots, scrapers, synthetic monitoring, or paid-ad clicks).",
            "If the influx is non-human, exclude those networks/ASNs from the performance metric and alerting so they do not distort the p75.",
            "If it is a genuine audience event (campaign or launch), re-baseline against it rather than reading the composition shift as a front-end or delivery regression."],
        "no_action":[
            "No action required; continue monitoring.",
            "Consider percentile-based alerting to reduce sensitivity to extreme-duration beacons."],
    }
    for a in actions.get(v["code"], actions["no_action"]):
        lines.append(f"- {a}")
    if cov and not cov.get("sufficient"):
        lines.append("- The change is broadly distributed beyond the named page types; widen the tracked page-group set (increase top_k) or analyze another dimension (country/network/device) to localise it.")
    lines.append("")
    lines.append("## Monitoring Notes")
    mon = (f.get("narrative_facts") or {}).get("monitoring")
    lines.append(mon or "Watch whether the p75 returns to baseline as the traffic "
                        "composition normalizes.")
    return "\n".join(lines)


# ------------------------------------------------------------- email html
def md_to_html(text):
    lines, html, in_list = text.splitlines(), [], False
    for line in lines:
        if line.startswith("- "):
            if not in_list:
                html.append("<ul>")
                in_list = True
            html.append(f"<li>{line[2:]}</li>")
            continue
        if in_list:
            html.append("</ul>")
            in_list = False
        if line.startswith("### "):
            html.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            html.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            html.append(f"<h1>{line[2:]}</h1>")
        elif line.strip() == "":
            html.append("")
        else:
            line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
            html.append(f"<p>{line}</p>")
    if in_list:
        html.append("</ul>")
    return ("<html><body style='font-family:Arial,sans-serif;max-width:720px'>"
            + "\n".join(html) + "</body></html>")


# ==================== email localization (translate the validated English) ====
# The English report is the single validated source. For non-English recipients
# we translate the finished English email via the gateway LLM, keeping every
# number, unit, URL and product/metric name verbatim, and verify that nothing
# load-bearing was dropped. On any failure the caller falls back to English.
_URL_RE = r"https?://[^\s)\]}>\"']+"
_LANG_NAMES = {"ko": "Korean"}

# Metric and Akamai product/technical names that MUST stay in English. They are
# swapped for opaque placeholders before translation and restored afterwards, so
# the model cannot translate them (prompt instructions alone were not reliable).
# Longest-first so multi-word names are protected before their abbreviations.
_PROTECTED_TERMS = [
    "Image & Video Manager", "Adaptive Acceleration", "Tiered Distribution",
    "Total Blocking Time", "Largest Contentful Paint", "First Contentful Paint",
    "Time to First Byte", "Interaction to Next Paint", "Cumulative Layout Shift",
    "First Input Delay", "Script Management", "Cloud Wrapper", "DataStream 2",
    "EdgeWorkers", "mPulse", "TBT", "LCP", "FCP", "TTFB", "INP", "CLS", "FID",
]


def _preserved_tokens(text):
    """Numbers (comma-normalized) and URLs that MUST survive translation."""
    nums = {m.replace(",", "") for m in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", text)}
    urls = set(re.findall(_URL_RE, text))
    return nums, urls


def _protect_terms(text):
    """Replace protected English terms with opaque ⟦X#⟧ placeholders."""
    mapping = {}
    for i, term in enumerate(_PROTECTED_TERMS):
        ph = f"⟦X{i}⟧"
        new, n = re.subn(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", ph, text)
        if n:
            text, mapping[ph] = new, term
    return text, mapping


def _translate_once(text, target_lang_name):
    protected, mapping = _protect_terms(text)
    prompt = (
        f"You are a senior web-performance analyst. Rewrite the following report in "
        f"fluent, natural {target_lang_name} for a professional audience.\n"
        "Guidance:\n"
        f"- Write idiomatic, easy-to-read {target_lang_name} as a native analyst would — "
        "convey the meaning naturally, do NOT translate word-for-word or keep stiff "
        "English sentence structure.\n"
        "- Keep every number, unit (ms, %, etc.) and URL EXACTLY as in the source — "
        "never add, drop, round, or reformat a number.\n"
        "- Do NOT translate or alter any ⟦X…⟧ placeholder token; copy each one exactly "
        "as-is, in place (these are product/metric names kept in English).\n"
        "- Preserve the Markdown structure: keep every '##' heading and every '-' bullet, "
        "and translate ALL of them through to the very last line — do not stop early.\n"
        "- Output only the translated Markdown. No code fences, no notes, no reasoning.\n\n"
        f"{protected}"
    )
    # long reports need more than the default 2048-token cap or the tail is cut off
    out = call_llm(prompt, max_tokens=4096)
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL | re.IGNORECASE)
    out = re.sub(r"</?think>", "", out)
    missing = [ph for ph in mapping if ph not in out]
    if missing:
        raise RuntimeError(f"translation dropped protected tokens: {missing[:3]}")
    for ph, term in mapping.items():
        out = out.replace(ph, term)
    return out.strip()


def localize_email(target_lang, subject, plain_md, max_attempts=2):
    """Translate the English email (subject + plain-Markdown body) into
    target_lang and return (subject, plain, html). Returns None on any failure —
    LLM error, unknown language, or a number/URL that did not survive
    translation — so the caller falls back to the English email. Numbers, units,
    URLs and product/metric names are required to be preserved verbatim."""
    if target_lang == "en":
        return subject, plain_md, md_to_html(plain_md)
    lang_name = _LANG_NAMES.get(target_lang)
    if not lang_name:
        return None

    # body is load-bearing: every number and URL must survive
    src_nums, src_urls = _preserved_tokens(plain_md)
    body = None
    for _ in range(max_attempts):
        try:
            cand = _translate_once(plain_md, lang_name)
        except Exception as exc:
            print(f"[i18n] body translation error: {exc}")
            continue
        c_nums, c_urls = _preserved_tokens(cand)
        if cand and src_nums <= c_nums and src_urls <= c_urls:
            body = cand
            break
        print(f"[i18n] retry ({target_lang}): missing numbers={sorted(src_nums - c_nums)[:5]} "
              f"urls={sorted(src_urls - c_urls)[:2]}")
    if body is None:
        print(f"[i18n] {target_lang} body failed number/URL preservation; falling back to English")
        return None

    # subject is best-effort: keep the English subject if translation is unsafe
    subj_out = subject
    subj_nums, _ = _preserved_tokens(subject)
    try:
        cand_s = _translate_once(subject, lang_name).splitlines()
        cand_s = cand_s[0].strip() if cand_s else ""
        cs_nums, _ = _preserved_tokens(cand_s)
        if cand_s and subj_nums <= cs_nums:
            subj_out = cand_s
    except Exception as exc:
        print(f"[i18n] subject translation error (keeping English): {exc}")

    return subj_out, body, md_to_html(body)


# ============================ v3 additions ============================
PG_TOKEN = "\u27e6PG:{}\u27e7"          # ⟦PG:unpacked⟧ — LLM-opaque placeholder

def page_token(segment):
    return PG_TOKEN.format(segment)

def render_page_tokens(text, url_map, label_map):
    """Deterministically replace ⟦PG:<seg>⟧ tokens with a customer-readable
    label + a concrete representative URL on FIRST mention, label-only after.
    This does NOT depend on the LLM reproducing any exact phrase, so URLs can
    never be silently dropped or mangled."""
    seen = set()
    def _repl(m):
        seg = m.group(1)
        label = label_map.get(seg, f"the '{seg}' page type")
        url = url_map.get(seg)
        if seg in seen or not url:
            return label
        seen.add(seg)
        return f"{label} (e.g., {url})"
    out = _re.sub(r"\u27e6PG:([^\u27e7]+)\u27e7", _repl, text)
    # tidy any accidental double article the LLM may have written before a token
    out = _re.sub(r"\b(the|The)\s+the\b", r"\1", out)
    return out


CAUSAL_WORDS = ("driver", "drivers", "cause", "caused", "causes", "root cause",
                "responsible for", "led to", "leading to", "due to")

def check_causal_misuse(text, symptom_labels):
    """Flag drafts that describe an ASSOCIATED SYMPTOM (e.g. browser cache hit
    rate) as a causal driver. Returns the offending symptom labels."""
    offenders = []
    low = text.lower()
    for lbl in symptom_labels:
        l = lbl.lower()
        if l not in low:
            continue
        for m in _re.finditer(_re.escape(l), low):
            window = low[max(0, m.start() - 60): m.end() + 60]
            if any(w in window for w in CAUSAL_WORDS):
                offenders.append(lbl)
                break
    return sorted(set(offenders))


# ============================ v6 validation layer ============================
# Fixes the deadlock and false-positive problems found in v5 operation:
#   - numbers we ourselves put in the prompt were never whitelisted
#   - a single soft violation discarded an otherwise-good draft
#   - the causal gate matched across sentence boundaries

# Shared numeric literal pattern. The leading minus MUST be captured: findings
# legitimately hold negative deltas (a residual p75 change of -44 ms), and
# reading that back as "44" made our own sentence fail the binding check.
NUMBER_RE = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?"

STRICT_SECTIONS = ("executive summary", "what changed", "what did not change")

def build_allowed_numbers(findings, findings_text, extra=()):
    """v6: whitelist = numeric values in findings  UNION  every number that
    literally appears in the prompt text we hand the model (playbook actions,
    lever names, hypotheses...). Without the second half the model is punished
    for faithfully quoting our own strings."""
    allowed = set(collect_numbers(findings))
    for m in re.finditer(NUMBER_RE, findings_text or ""):
        try:
            allowed.add(round(float(m.group(0).replace(",", "")), 2))
        except ValueError:
            pass
    for v in extra:
        try:
            allowed.add(round(float(v), 2))
        except (TypeError, ValueError):
            pass
    return allowed


def _split_sections(text):
    """Return [(section_title_lower, body), ...] for a markdown report."""
    parts = re.split(r"^##\s*(.+)$", text, flags=re.MULTILINE)
    out, i = [], 1
    if parts and parts[0].strip():
        out.append(("", parts[0]))
    while i + 1 < len(parts) + 1 and i < len(parts):
        title = parts[i].strip().lower()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        out.append((title, body))
        i += 2
    return out


def validate_report_numbers_v6(report_text, allowed, small_int_max=15):
    """Section-aware number validation. Numbers inside claim sections are HARD
    violations; numbers elsewhere (recommendations, monitoring, hypotheses —
    where product names and protocol numbers legitimately appear) are SOFT and
    can be auto-repaired instead of triggering a full regeneration."""
    hard, soft = [], []
    for title, body in _split_sections(report_text):
        body_wo_urls = re.sub(r"https?://\S+", "", body)
        strict = any(s in title for s in STRICT_SECTIONS)
        for m in re.finditer(NUMBER_RE, body_wo_urls):
            raw = m.group(0).replace(",", "")
            try:
                v = float(raw)
            except ValueError:
                continue
            if v <= small_int_max and v == int(v):
                continue
            if any(abs(v - a) <= 0.51 for a in allowed):
                continue
            (hard if strict else soft).append(m.group(0))
    return {"hard": sorted(set(hard)), "soft": sorted(set(soft))}


# ---------------------------------------------------------- causal gate v6
CAUSAL_PATTERNS = [
    r"\bis (?:the|a|one of the)?\s*(?:most significant |main |primary |key |top )?"
    r"(?:driver|cause|root cause|reason)\b",
    r"\bwas (?:the|a)\s*(?:driver|cause|root cause|reason)\b",
    r"\bdrove\b", r"\bcaused\b", r"\bled to\b", r"\bresponsible for\b",
    r"\bmade the (?:site|page|experience) slow", r"\bstemmed from\b",
    r"\bthe culprit\b", r"\bis what (?:made|caused)\b",
]
NEGATION_MARKERS = ("not a cause", "not the cause", "not a driver",
                    "not the driver", "rather than a cause", "not because",
                    "is not responsible", "indicator", "symptom",
                    "not a performance cause")


def _sentences(text):
    return re.split(r"(?<=[.!?])\s+|\n", text)


def check_causal_misuse_v6(text, symptom_labels):
    """v6: sentence-scoped and syntactically bound. A symptom is flagged only
    when a causal construction appears IN THE SAME SENTENCE and that sentence
    is not explicitly disclaiming causality. Deliberately conservative — the
    critic pass handles subtler cases."""
    offenders = []
    for sent in _sentences(text):
        low = sent.lower()
        if not low.strip():
            continue
        if any(n in low for n in NEGATION_MARKERS):
            continue
        if not any(re.search(p, low) for p in CAUSAL_PATTERNS):
            continue
        for lbl in symptom_labels:
            if lbl.lower() in low:
                offenders.append(lbl)
    return sorted(set(offenders))


# ------------------------------------------------------- repair & scoring
def repair_soft_numbers(report_text, soft_numbers):
    """Deterministically neutralize soft violations: drop the offending
    numeric token (and a bare parenthetical wrapper if that's all it held)
    rather than discarding an otherwise-valid draft."""
    out = report_text
    units = r"(?:\s*(?:ms|s|kb|mb|gb|%|px|KB|MB|GB|MS))?"
    for num in soft_numbers:
        out = re.sub(r"\s*\(\s*" + re.escape(num) + units + r"\s*\)", "", out)
        out = re.sub(r"(?<![\w.])" + re.escape(num) + units + r"(?![\w.])", "", out)
    out = re.sub(r"\(\s*[/,;]?\s*\)", "", out)      # empty parens left behind
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,;])", r"\1", out)
    return out


def score_draft(num_result, raw_feats, causal_bad, scope_bad, has_summary):
    """Lower is better. Hard problems weigh far more than soft ones so a
    near-miss draft still beats the generic template."""
    return (100 * len(num_result["hard"]) + 100 * len(raw_feats)
            + 60 * len(causal_bad) + 60 * len(scope_bad)
            + 5 * len(num_result["soft"]) + (0 if has_summary else 200))


# ========================== v6.1: draft normalization ==========================
def normalize_draft(text):
    """Absorb harmless formatting variance instead of rejecting it. Strips code
    fences and <think> blocks (Qwen3 emits these), and normalizes any heading
    style to '## Title'. Heading spelling is unrelated to factual accuracy, so
    tolerating it saves regeneration cycles on smaller models."""
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"^\s*```[a-zA-Z]*\s*\n?", "", t)
    t = re.sub(r"\n?```\s*$", "", t)
    t = re.sub(r"^\s*\*\*(.{3,60}?)\*\*\s*:?\s*$", r"## \1", t, flags=re.M)
    t = re.sub(r"^\s{0,3}#{1,6}\s*\d+[.)]\s*", "## ", t, flags=re.M)
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "## ", t, flags=re.M)
    return t.strip()


REQUIRED_SECTION = r"^##\s*executive\s+summary"

def has_required_structure(text):
    return bool(re.search(REQUIRED_SECTION, text, re.M | re.I))


# ===================== v6.1: year = hard violation anywhere =====================
def validate_report_numbers_v61(report_text, allowed, small_int_max=15):
    """As v6, plus: a bare 4-digit year (19xx/20xx) is never a legitimate metric
    in this report, so it is a HARD violation regardless of section."""
    res = validate_report_numbers_v6(report_text, allowed, small_int_max)
    promoted = [n for n in res["soft"] if re.fullmatch(r"(19|20)\d{2}", n.replace(",", ""))]
    if promoted:
        res = {"hard": sorted(set(res["hard"]) | set(promoted)),
               "soft": [n for n in res["soft"] if n not in promoted]}
    return res


# ================== v6.1: model-independent example-URL injection ==================
def inject_segment_urls(text, url_map, label_map, focus_segments=None):
    """Guarantees every focus section carries a concrete example URL WITHOUT
    depending on the model emitting anything. Three stages:
      1. resolve ⟦PG:seg⟧ tokens (if the model cooperated),
      2. otherwise annotate the first plain-prose mention of the segment name
         (quoted / hyphen / underscore / case variants),
      3. append a 'Page Types Referenced' block for anything still missing.
    """
    out = text

    seen = set()
    def _tok(m):
        seg = m.group(1)
        lbl = label_map.get(seg, f"the '{seg}' page type")
        url = url_map.get(seg)
        if seg in seen or not url:      # annotate the first mention only
            return lbl
        seen.add(seg)
        return f"{lbl} (e.g., {url})"
    out = re.sub(r"\u27e6PG:([^\u27e7]+)\u27e7", _tok, out)

    annotated = {s for s, u in url_map.items() if u and u in out}
    # Stage 2 is restricted to the FOCUS sections and requires the mention to
    # look like a section reference (quoted, or next to section/page wording).
    # Without this a group named e.g. "event" would match the ordinary English
    # word in "campaign or event launch".
    ctx = r"(?:page\s+section|section|page|pages|area|group)"
    for seg in (focus_segments or []):
        url = url_map.get(seg)
        if not url or seg in annotated:
            continue
        variants = sorted({seg, seg.replace("-", " "), seg.replace("_", " ")},
                          key=len, reverse=True)
        name = "(?:" + "|".join(re.escape(v) for v in variants) + ")"
        candidates = [
            r"[\"'\u201c]" + name + r"[\"'\u201d]",            # quoted mention
            name + r"\s+" + ctx,                                # "unpacked section"
            ctx + r"\s+" + name,                                # "section unpacked"
        ]
        for pat in candidates:
            m = re.search(r"(?<![\w/-])" + pat + r"(?![\w/-])", out, re.IGNORECASE)
            if m:
                out = out[:m.end()] + f" (e.g., {url})" + out[m.end():]
                annotated.add(seg)
                break

    missing = [s for s in (focus_segments or [])
               if s not in annotated and url_map.get(s)]
    if missing:
        block = ["", "## Page Types Referenced"]
        block += [f"- {label_map.get(s, s)}: {url_map[s]}" for s in missing]
        out = out.rstrip() + "\n" + "\n".join(block)
    return out


def verify_urls_present(text, url_map, focus_segments):
    """Final assertion: which focus sections still lack their example URL."""
    return [s for s in focus_segments if url_map.get(s) and url_map[s] not in text]


# ================== v6.1: number-context binding (misassignment) ==================
# Metric buckets are derived from the FINDINGS KEY PATHS rather than a
# hand-written list of fields. Hand enumeration silently missed
# coverage.*_p75_delta and then localization.excluded_p75, each time rejecting
# our own pre-written sentence. Any future key whose name carries the metric
# keyword is now picked up automatically.
BINDING_KEY_RULES = {
    "p75":           ("p75", "ci95"),
    "share":         ("share",),
    "traffic":       ("share",),
    "cache":         ("cacherate",),
    "session-entry": ("landing",),
    "landing":       ("landing",),
    "mix effect":    ("mix_effect", "within_effect", "total_delta"),
    "composition":   ("mix_effect", "within_effect", "total_delta"),
}
# Every numeric under these top-level keys belongs to the metric named here,
# even when the individual field name does not repeat it (headline.delta_ms).
BINDING_SECTION_RULES = {"headline": "p75", "localization": "p75"}


def _walk_numeric(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numeric(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_numeric(v, path)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield path, float(obj)


def build_metric_bindings(findings):
    """Map a metric keyword to the values legitimately associated with it.
    Catches what a plain whitelist cannot: a number that EXISTS in findings but
    is attached to the wrong metric (e.g. quoting the mean-based decomposition
    total as the p75 change)."""
    bind = {k: set() for k in BINDING_KEY_RULES}
    for path, value in _walk_numeric(findings):
        low = path.lower()
        top = low.split(".")[0]
        section_metric = BINDING_SECTION_RULES.get(top)
        if section_metric:
            bind[section_metric].add(round(value, 2))
        for metric, keywords in BINDING_KEY_RULES.items():
            if any(kw in low for kw in keywords):
                bind[metric].add(round(value, 2))
    return {k: v for k, v in bind.items() if v}


def check_number_binding(report_text, bindings, small_int_max=15, preapproved=()):
    """Flag a number only when it cannot belong to ANY metric mentioned in its
    sentence. A sentence often carries several metrics legitimately (share and
    p75, session-entry and cache rate), so judging every number against a single
    keyword produced false rejections. `preapproved` holds numbers taken from
    text we supplied ourselves, which are always acceptable."""
    pre = {round(float(v), 2) for v in preapproved if isinstance(v, (int, float))}
    issues = []
    for sent in re.split(r"(?<=[.!?])\s+|\n", report_text):
        low = sent.lower()
        if not low.strip():
            continue
        keys = [k for k in bindings if k in low]
        if not keys:
            continue
        allowed_vals = set().union(*(bindings[k] for k in keys)) | pre
        clean = re.sub(r"https?://\S+", "", sent)
        for m in re.finditer(NUMBER_RE, clean):
            try:
                v = float(m.group(0).replace(",", ""))
            except ValueError:
                continue
            if v <= small_int_max and v == int(v):
                continue
            if not any(abs(v - a) <= 0.51 for a in allowed_vals):
                issues.append(f"'{m.group(0)}' used with '{keys[0]}'")
    return sorted(set(issues))


def numbers_in_text(text):
    """Every numeric literal appearing in text we hand the model."""
    out = set()
    for m in re.finditer(NUMBER_RE, text or ""):
        try:
            out.add(round(float(m.group(0).replace(",", "")), 2))
        except ValueError:
            pass
    return out


def _collect_label_literals():
    """Numeric constants baked into our own descriptive segment labels — RTT and
    memory bucket boundaries such as "51-150ms RTT" or ">150ms RTT". These are
    label VOCABULARY, not claimed metric values, so when a bucket label lands in
    a supplied fact (e.g. focus_growth names the '>150ms RTT' sub-segment that
    grew) its embedded '150' must not be misread by number-binding as a metric
    number bound to 'traffic'/'share'. Preapproving them keeps our own text from
    tripping our own gate — the deadlock that failed the 7-31 LCP/FCP files."""
    nums = set()
    for mapping in _BREAKDOWN_LABELS.values():
        for label in mapping.values():
            nums |= numbers_in_text(label)
    return nums


LABEL_LITERAL_NUMBERS = _collect_label_literals()


def collect_supplied_text(findings):
    """Every string the prompt asks the model to reuse. self-check must cover
    ALL of it: v6.5 checked only narrative_facts, so the localization sentence
    that exists only in section_facts slipped through and deadlocked the loop."""
    supplied = {}
    for key, sentence in (findings.get("narrative_facts") or {}).items():
        supplied[f"narrative_facts[{key}]"] = sentence
    for section, sentences in (findings.get("section_facts") or {}).items():
        for i, sentence in enumerate(sentences):
            supplied[f"section_facts[{section}][{i}]"] = sentence
    for entry in (findings.get("remediation_playbook") or []):
        supplied[f"playbook[{entry.get('id')}]"] = (
            entry.get("action", "") + " " + " ".join(entry.get("levers", [])))
    for i, h in enumerate(findings.get("hypotheses") or []):
        supplied[f"hypotheses[{i}]"] = h
    return supplied


def collect_resource_numbers(findings):
    """Resource-probe figures (request-count / byte-weight medians and their %
    change) are pipeline-supplied resource numbers. A local-regression fact or
    recommendation legitimately mentions BOTH 'p75' and these resource numbers in
    one sentence, which would make the binding check wrongly judge e.g. '174' or
    '6.1' as 'used with p75'. Preapprove them, like the segment-label literals."""
    nums = set()
    for r in ((findings.get("segments") or {}).get("focus_list") or []):
        rp = r.get("resource_probe") or {}
        for d in rp.values():
            if isinstance(d, dict):
                for k in ("normal_median", "anomaly_median", "delta_pct"):
                    v = d.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        nums.add(round(float(v), 2))
    return nums


def collect_influx_numbers(findings):
    """v6.9.34 (#10a): the influx fact legitimately states the reweight split
    (counterfactual/anomaly p75 and the mix/within ms) in a sentence that also
    contains the word 'traffic' — itself a binding keyword whose allowed values are
    shares/counts, not ms. Preapprove the influx figures (like resource numbers) so
    the honest composition split is not flagged as a 'number used with traffic'."""
    ix = findings.get("influx") if isinstance(findings, dict) else None
    if not isinstance(ix, dict):
        return set()
    nums = set()
    for k in ("q_normal", "q_counterfactual", "q_anomaly", "total_delta_ms",
              "mix_effect_ms", "within_effect_ms"):
        v = ix.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            nums.add(round(float(v), 2))
    return nums


def self_check_supplied_text(findings_or_facts, bindings, allowed_numbers):
    """Guard rail learned the hard way three times (the '103' lever, the
    pre-written fact sentences, the localization sentence): ANY text we give the
    model must pass our own validators, or the model is punished for obeying us
    and the retry loop cannot converge. Run before the LLM loop and fix the
    pipeline, not the model."""
    supplied = (collect_supplied_text(findings_or_facts)
                if isinstance(findings_or_facts, dict)
                and ("narrative_facts" in findings_or_facts
                     or "section_facts" in findings_or_facts)
                else dict(findings_or_facts))
    # numbers that are our own descriptive vocabulary, not metric claims: segment
    # label boundaries (e.g. '150' in '>150ms RTT') and resource-probe figures
    # (request count / byte weight) that share a sentence with 'p75'. Exempt them
    # from both the binding check and the whitelist check.
    supplied_literals = LABEL_LITERAL_NUMBERS | (
        collect_resource_numbers(findings_or_facts) | collect_influx_numbers(findings_or_facts)
        if isinstance(findings_or_facts, dict) else set())
    allowed_with_labels = set(allowed_numbers) | supplied_literals
    bugs = []
    for key, sentence in supplied.items():
        if not isinstance(sentence, str):
            continue
        bad = check_number_binding(sentence, bindings, preapproved=supplied_literals)
        if bad:
            bugs.append(f"{key} fails number-binding: {bad}")
        degen = check_degenerate_comparison(sentence)
        if degen:
            bugs.append(f"{key} {degen}")
        unknown = [n for n in numbers_in_text(sentence)
                   if not any(abs(n - a) <= 0.51 for a in allowed_with_labels)]
        if unknown:
            bugs.append(f"{key} has numbers outside the whitelist: {unknown}")
    return bugs


def drop_failed_supplied_text(findings, bugs):
    """v6.9.25: remove exactly the supplied sentences our own gates rejected, from
    every place collect_supplied_text() draws them (narrative_facts, section_facts,
    hypotheses, remediation_playbook). A wording bug then degrades the report
    gracefully instead of aborting delivery of a real anomaly. Mutates `findings`;
    returns the dropped supplied keys.

    Keys are matched against the bug strings, each of which self_check emits as
    f"{key} ...", so a key is a safe, unambiguous prefix (every key is unique and
    bracket-terminated, so one key is never a space-delimited prefix of another)."""
    supplied = collect_supplied_text(findings)
    bad_keys = [k for k in supplied if any(b == k or b.startswith(k + " ") for b in bugs)]
    if not bad_keys:
        return []
    bad_values = {supplied[k] for k in bad_keys if isinstance(supplied[k], str)}

    nf = findings.get("narrative_facts")
    if isinstance(nf, dict):
        findings["narrative_facts"] = {k: v for k, v in nf.items() if v not in bad_values}
    sf = findings.get("section_facts")
    if isinstance(sf, dict):
        findings["section_facts"] = {sec: [s for s in sents if s not in bad_values]
                                     for sec, sents in sf.items()}
    hy = findings.get("hypotheses")
    if isinstance(hy, list):
        findings["hypotheses"] = [h for h in hy if h not in bad_values]
    pb = findings.get("remediation_playbook")
    if isinstance(pb, list):
        findings["remediation_playbook"] = [
            e for e in pb
            if (e.get("action", "") + " " + " ".join(e.get("levers", []))) not in bad_values]
    return bad_keys

def segment_self_regression_scan(df, dims, timer_col="timer", label_col="label",
                                 min_n=300, floor_ms=50.0, excess_floor=None,
                                 max_hotspots=3):
    """v6.9.16 (Gap 3) / v6.9.22 (excess-hotspot): find segment VALUES (in any of
    `dims` — country/isp/device) that slowed MORE than the site overall — a genuine
    hotspot — rather than a large-share 'passenger' that only looks slow because it
    carries a slow sub-population (e.g. Mobile at 73% share appears slow only
    because Korea's traffic flows through it). A value is a hotspot when its own
    p75 rise EXCEEDS the sitewide p75 rise by >= excess_floor; hotspots are ranked
    by IMPACT = anomaly_share x excess (above-average burden weighted by reach) and
    de-duplicated by MARGINAL INDEPENDENCE — a hotspot that disappears once an
    already-named hotspot is removed (e.g. a Korean ISP inside the Korea market) is
    dropped. Falls back to a flat delta floor + contribution rank when excess_floor
    is None (older callers)."""
    is_n = df[label_col] == 0
    tot_n = int(is_n.sum()); tot_a = int((~is_n).sum())
    if tot_n == 0 or tot_a == 0:
        return []
    def _p75(mask):
        s = pd.to_numeric(df.loc[mask, timer_col], errors="coerce").dropna()
        return float(np.nanpercentile(s, 75)) if len(s) else float("nan")
    site_n, site_a = _p75(is_n), _p75(~is_n)
    site_delta = (site_a - site_n) if (site_n == site_n and site_a == site_a) else 0.0

    cands = []
    for dim in dims:
        if dim not in df:
            continue
        key = df[dim].astype(str)
        for val in key[~is_n].value_counts().index:      # values seen in the anomaly window
            m_n = is_n & (key == val); m_a = (~is_n) & (key == val)
            nn = int(m_n.sum()); na = int(m_a.sum())
            if nn < min_n or na < min_n:
                continue
            pn = _p75(m_n); pa = _p75(m_a)
            if not (pn == pn and pa == pa):
                continue
            # v6.9.33 (#9 guard): a hotspot must have slowed in ABSOLUTE terms. A
            # segment whose p75 fell can still have positive excess when the whole
            # site improved more, but it is not "where the regression concentrated"
            # — and the concentration template says "p75 rose from pn to pa", which
            # contradicts pa < pn. Require a real slowdown. (Widening the scan to
            # connectiontype in #9 surfaced this latent case; the guard fixes all dims.)
            if (pa - pn) <= 0:
                continue
            sn = nn / tot_n * 100.0; sa = na / tot_a * 100.0
            excess = (pa - pn) - site_delta
            if excess_floor is not None:
                if excess < excess_floor:
                    continue                              # not worse than the site -> passenger
            elif (pa - pn) < floor_ms:                    # legacy fallback
                continue
            cands.append({"dim": dim, "segment": str(val),
                          "p75_normal": round(pn, 1), "p75_anomaly": round(pa, 1),
                          "delta_ms": round(pa - pn, 1),
                          "share_normal_pct": round(sn, 2), "share_anomaly_pct": round(sa, 2),
                          "share_delta_pp": round(sa - sn, 2),
                          "traffic_grew": bool(sa - sn > 1.0),
                          "excess_ms": round(excess, 1),
                          "impact": round(sa / 100.0 * max(excess, 0.0), 1),
                          "contribution": round(sa / 100.0 * (pa - pn), 1)})
    if excess_floor is None:
        cands.sort(key=lambda r: -r["contribution"])
        return cands[:8]

    # rank by impact, then keep only hotspots that survive after removing the rows
    # already claimed by a higher-impact hotspot (marginal independence dedup).
    cands.sort(key=lambda r: -r["impact"])
    selected = []
    claimed = pd.Series(False, index=df.index)
    for r in cands:
        if len(selected) >= max_hotspots:
            break
        cm = df[r["dim"]].astype(str) == r["segment"]
        keep = ~claimed
        sub_n = is_n & keep & cm; sub_a = (~is_n) & keep & cm
        if int(sub_a.sum()) < min_n or int(sub_n.sum()) < min_n:
            continue                                      # mostly inside an already-named hotspot
        pn2, pa2 = _p75(sub_n), _p75(sub_a)
        kn, ka = (is_n & keep), ((~is_n) & keep)
        sd2 = (_p75(ka) - _p75(kn))
        if not (pn2 == pn2 and pa2 == pa2) or (pa2 - pn2) <= 0 or ((pa2 - pn2) - sd2) < excess_floor:
            continue                                      # explained by a named hotspot -> drop
        selected.append(r)
        claimed = claimed | cm
    return selected


def component_attribution(df, timer_col="timer", label_col="label", floor_ms=50.0,
                          backend_col="backend", waiting_col="waiting", uno_col="uno"):
    """v6.9.17 (Gap 2): attribute a paint metric's (FCP/LCP) p75 rise to the LAYER
    it lives in — delivery (waiting/TTFB), backend (server/app), or frontend
    (render = metric - backend, per the metric definition). Returns the dominant
    `cause` — the single source of truth that the narrative and the action routing
    both read, so a coarse flag can no longer send an action to the wrong layer —
    plus the per-component p75 values/deltas. Only meaningful for paint metrics;
    returns None when the backend column is absent (older data / non-paint)."""
    if backend_col not in df:
        return None
    is_n = df[label_col] == 0
    def _p75(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return float(np.nanpercentile(s, 75)) if len(s) else float("nan")
    def _delta(series):
        n = _p75(series[is_n]); a = _p75(series[~is_n])
        if not (n == n and a == a):
            return {"normal": None, "anomaly": None, "delta": None}
        return {"normal": round(n, 1), "anomaly": round(a, 1), "delta": round(a - n, 1)}
    t = pd.to_numeric(df[timer_col], errors="coerce")
    bk = pd.to_numeric(df[backend_col], errors="coerce")
    res = {"total": _delta(t), "backend": _delta(bk), "frontend": _delta(t - bk)}
    if waiting_col in df:
        res["waiting"] = _delta(pd.to_numeric(df[waiting_col], errors="coerce"))
    if uno_col in df:
        res["uno"] = _delta(pd.to_numeric(df[uno_col], errors="coerce"))
    # INDEPENDENT, ADDITIVE layers of the metric rise. Per mPulse / Navigation
    # Timing, the metric splits into three NON-OVERLAPPING spans (waiting is INSIDE
    # backend, so comparing waiting vs backend as siblings would double-count it):
    #   metric = backend + frontend ; backend = (backend - waiting) + waiting
    #   => metric_delta = nav_overhead(backend-waiting) + delivery(waiting) + frontend(metric-backend)
    #   - delivery      = waiting  = requestStart -> first byte = CDN + origin (first-byte/TTFB)
    #   - nav_overhead  = backend - waiting = navigationStart -> requestStart = redirects, DNS,
    #                     TCP, TLS, service worker/cache, client-hints (Critical-CH) restart, unload,
    #                     and Unattributed Navigation Overhead (UNO). NOT server processing (that is
    #                     inside waiting) — it is the pre-request browser/network overhead.
    #   - frontend      = metric - backend = first byte -> paint = browser rendering
    bd = res["backend"]["delta"]
    fd = res["frontend"]["delta"]
    wd = res.get("waiting", {}).get("delta")
    layers = {}
    if wd is not None:
        layers["delivery"] = round(wd, 1)                       # first-byte / TTFB (CDN + origin)
        if bd is not None:
            layers["nav_overhead"] = round(bd - wd, 1)         # pre-request overhead (redirect/DNS/TLS/conn/SW/UNO)
    elif bd is not None:
        layers["backend"] = round(bd, 1)                        # no waiting split available
    if fd is not None:
        layers["frontend"] = round(fd, 1)
    res["layers"] = layers
    material = {k: v for k, v in layers.items() if v >= floor_ms}
    res["material_layers"] = material          # layers the narrative may name as (secondary) contributors
    res["floor_ms"] = floor_ms
    if not material:
        res["cause"] = "broad"
    else:
        tot = sum(material.values())
        top = max(material, key=material.get)
        # single cause only when one layer clearly dominates; else a broad,
        # multi-layer rise (naming one layer would mislead).
        res["cause"] = top if (tot > 0 and material[top] / tot >= 0.60) else "broad"
    return res


def _reqcount_fell(rp, floor_pct=-15.0):
    """v6.9.14 (P4): True + (normal, anomaly) medians when a focus page's request
    count dropped materially. 'not heavier' includes 'materially lighter', so a
    big drop must NOT be phrased as 'essentially the same page weight'."""
    rc = (rp or {}).get("requestcount") or {}
    dp = rc.get("delta_pct")
    if dp is not None and dp <= floor_pct and "normal_median" in rc:
        return True, rc["normal_median"], rc["anomaly_median"]
    return False, None, None


# ===================== v6.9.32: single resolved primary cause =====================
def resolve_primary_cause(component, delivery, delivery_relevant):
    """v6.9.32: ONE authoritative cause-layer that every narrative section reads,
    so Executive Summary, What Changed, Recommended Actions, Monitoring Notes and
    What Did Not Change can no longer disagree about whether the driver is the
    delivery layer (CDN/origin) or the front end.

    Why this exists: the cause used to be decided independently in several places —
    select_verdict (from delivery_health), build_narrative_facts /
    route_actions_by_cause / derive_hypotheses (from component_attribution), and the
    monitoring / What-Did-Not-Change fallbacks (from delivery.verdict). The
    paint-metric BODY had already migrated to component_attribution.cause while the
    verdict sentence, monitoring note and What-Did-Not-Change line still read the
    delivery-health verdict, so a front-end-dominated FCP/LCP rise printed
    'investigate CDN/origin first' next to 'this is a front-end issue'. This resolves
    the layer ONCE and the stragglers read it here instead of re-deciding it.

    Authority order:
      * paint metrics (FCP/LCP): component_attribution.cause is authoritative
        (delivery | frontend | nav_overhead | backend | broad).
      * no component split (TTFB / TBT / older data): fall back to delivery_health —
        'delivery' only when delivery is relevant AND degraded, else None (a
        mix/within or segment story, not a layer-cause story).

    Returns {"layer": <str|None>, "is_delivery": bool, "source": <str>}.
    """
    ca = component or {}
    if ca.get("cause"):
        layer = ca["cause"]
        return {"layer": layer, "is_delivery": (layer == "delivery"),
                "source": "component_attribution"}
    if delivery_relevant and (delivery or {}).get("verdict") == "degraded":
        return {"layer": "delivery", "is_delivery": True, "source": "delivery_health"}
    return {"layer": None, "is_delivery": False, "source": "none"}


def segment_label_and_word(entry):
    """(human label, dimension word) for a segment self-regression / mover entry
    keyed by {'dim','segment'}. Single source for the region / ISP / device-type
    wording reused by the concentration fact, the monitoring note and action
    routing — so the labels can never drift between those sections."""
    dim, seg = entry["dim"], entry["segment"]
    word = {"country": "region", "isp": "network (ISP)",
            "deviceType": "device type",
            "connectiontype": "connection type"}.get(dim, dim)
    if dim == "country":
        label = humanize_region(seg)
        # v6.9.33 (#10d): several region names already carry an article ("the United
        # States", "the UK", "the Philippines", "the UAE", "the Netherlands", "the
        # Levant"). Every caller of this helper prepends "the {label} {word}", which
        # doubled it to "the the United States region". Strip a leading article here;
        # standalone uses of humanize_region (e.g. "the United States grew …") are
        # unaffected because they do not go through this helper.
        if label[:4].lower() == "the ":
            label = label[4:]
    else:
        label = seg
    return label, word


# ===================== v6.1: pre-rendered fact sentences =====================
def build_narrative_facts(findings):
    """Python writes the sentences for every load-bearing figure; the model is
    told to reuse them. This removes the need for the model to pick the right
    field out of a large JSON — the root cause of number misassignment."""
    facts = {}
    # v6.9.16 (Gap 3): if a segment (region/ISP/device) regressed on its own —
    # especially with flat/falling traffic — lead with it as the concentration.
    # Generic: the value comes from the data, never hard-coded. Before->after
    # only (no raw delta) so p75/share numbers bind cleanly to their own metrics.
    _ssr = (findings.get("segment_self_regressions") or [])
    # v6.9.26 (#1): when the sitewide verdict is no_action the change was below the
    # actionable threshold, so these segment movers are reported for MONITORING, not
    # as a confirmed regression. Reframe the wording (numbers unchanged) so the body
    # no longer asserts "the regression is concentrated ..." under a no-action headline.
    _na = ((findings.get("verdict") or {}).get("code") == "no_action")
    # v6.9.33 (#8): for a delivery-cause verdict the segment's rise IS the delivery
    # regression surfacing here, not an app/page-level 'self-slowdown'. Route the
    # tail through primary_cause (single source) so this concentration line can't
    # read as a parallel cause welded onto the delivery verdict. For TTFB (component
    # None) primary_cause falls back to delivery_health, so a delivery TTFB lands here.
    _is_deliv = bool((findings.get("primary_cause") or {}).get("is_delivery"))
    if _ssr:
        _t = _ssr[0]
        _lab, _dw = segment_label_and_word(_t)
        _lead = ("The largest single-segment movement was in the"
                 if _na else "The regression is concentrated in the")
        if _t.get("traffic_grew"):
            if _na:
                facts["segment_concentration"] = (
                    f"{_lead} {_lab} {_dw}: its p75 rose from "
                    f"{fmt_ms(_t['p75_normal'])} to {fmt_ms(_t['p75_anomaly'])} and its traffic share "
                    f"grew from {fmt_pct(_t['share_normal_pct'])} to {fmt_pct(_t['share_anomaly_pct'])} — "
                    f"shown for monitoring, as the sitewide change stayed below the actionable threshold.")
            else:
                facts["segment_concentration"] = (
                    f"{_lead} {_lab} {_dw}: its p75 rose from "
                    f"{fmt_ms(_t['p75_normal'])} to {fmt_ms(_t['p75_anomaly'])} and its traffic share also "
                    f"grew from {fmt_pct(_t['share_normal_pct'])} to {fmt_pct(_t['share_anomaly_pct'])}, so "
                    f"part of the sitewide rise is this segment growing and "
                    + ("part is its delivery (CDN + origin) slowing."
                       if _is_deliv else "part is it slowing on its own."))
        else:
            # v6.9.25: when the share did not move at the reported precision both
            # endpoints format to the same value, and "from X to X" is a degenerate
            # comparison that trips our own integrity gate — which aborted delivery
            # of a real FCP self-regression (Unknown ISP, share 2.1%->2.1%) on
            # 2026-11-24. The flat share is not the story here (the self-slowdown is),
            # so state it without a no-op before->after range; number-free in the flat
            # case keeps it validator-safe. Mirrors the v6.9.14 collapse already used
            # for the excluded-p75 line.
            _sn, _sa = fmt_pct(_t["share_normal_pct"]), fmt_pct(_t["share_anomaly_pct"])
            if _sn == _sa:
                _share_clause = "while its traffic share stayed essentially flat"
            else:
                _tr = "fell" if _t["share_delta_pp"] < 0 else "rose"
                _share_clause = f"while its traffic share {_tr} from {_sn} to {_sa}"
            if _na:
                facts["segment_concentration"] = (
                    f"{_lead} {_lab} {_dw}: its p75 rose from "
                    f"{fmt_ms(_t['p75_normal'])} to {fmt_ms(_t['p75_anomaly'])} {_share_clause} — shown for "
                    f"monitoring, as the sitewide change stayed below the actionable threshold.")
            else:
                facts["segment_concentration"] = (
                    f"{_lead} {_lab} {_dw}: its p75 rose from "
                    f"{fmt_ms(_t['p75_normal'])} to {fmt_ms(_t['p75_anomaly'])} {_share_clause} — "
                    + ("the delivery regression (CDN + origin) concentrates here, not a traffic-mix effect."
                       if _is_deliv else
                       "a genuine self-slowdown in this segment, not a traffic-mix effect."))

    # v6.9.17 (Gap 2): which LAYER the paint-metric rise lives in. Reads the single
    # `cause` so the story can't send the reader to the wrong layer. No 'p75'/'share'
    # keyword and only findings-sourced numbers, so it binds cleanly.
    # v6.9.18 (Gap 2 fix): waiting is INSIDE backend, so the layers are additive.
    # v6.9.23 (mPulse taxonomy fix): the three NON-OVERLAPPING layers are
    #   delivery(waiting=CDN+origin) / pre-request overhead(backend-waiting=redirect,
    #   DNS, TLS, connection, service worker, Critical-CH restart, UNO) / front-end
    #   (metric-backend). Server processing lives INSIDE waiting, so backend-waiting is
    #   NOT "server processing". Word every layer from its ACTUAL before->after (never
    #   hard-code 'flat'), name the dominant layer as the cause, and honestly flag any
    #   OTHER material layer as a secondary contributor.
    _ca = findings.get("component_attribution") or {}
    _cause = _ca.get("cause")
    def _cv(k):
        return _ca.get(k) or {}
    _wv, _bv, _fe = _cv("waiting"), _cv("backend"), _cv("frontend")
    _uno = _cv("uno")
    _mat = _ca.get("material_layers") or {}
    _floor = _ca.get("floor_ms") or 50
    if _cause:
        # primary-clause phrase per layer (only findings-sourced ms values)
        def _phrase(layer):
            if layer == "delivery":
                # v6.9.31 (#6): unify the waiting-layer label as "waiting" (CDN + origin
                # response), keeping "Backend(TTFB)" for the full backend window. The old
                # text called this layer "first-byte", which collided with Backend(TTFB)
                # (also measured to the first byte) and read as a self-contradiction.
                return (f"waiting time (delivery — CDN + origin) from "
                        f"{fmt_ms(_wv['normal'])} to {fmt_ms(_wv['anomaly'])}")
            if layer == "frontend":
                return (f"front-end rendering from {fmt_ms(_fe['normal'])} to {fmt_ms(_fe['anomaly'])}")
            # nav_overhead: the pre-request gap = Backend(TTFB) minus waiting
            return (f"pre-request overhead (redirects, DNS/TLS/connection, service worker, "
                    f"client-hints restart, or unattributed nav overhead) — Backend(TTFB) went "
                    f"{fmt_ms(_bv['normal'])} to {fmt_ms(_bv['anomaly'])} while waiting (CDN + origin) held near "
                    f"{fmt_ms(_wv['normal'])} to {fmt_ms(_wv['anomaly'])}")
        # secondary-clause phrase (shorter; "also rose")
        def _sec(layer):
            if layer == "delivery":
                return (f"waiting time (delivery) also rose "
                        f"({fmt_ms(_wv['normal'])} to {fmt_ms(_wv['anomaly'])})")
            if layer == "frontend":
                return (f"front-end rendering also rose "
                        f"({fmt_ms(_fe['normal'])} to {fmt_ms(_fe['anomaly'])})")
            return (f"pre-request overhead also rose "
                    f"(Backend(TTFB) {fmt_ms(_bv['normal'])} to {fmt_ms(_bv['anomaly'])})")
        _tail = {
            "delivery": "This is primarily a delivery (CDN/origin) issue.",
            "frontend": "This is a front-end issue, not delivery (CDN/origin) or pre-request overhead.",
            "nav_overhead": ("The extra time is before the request goes out (redirects, DNS/TLS/connection, "
                             "service worker, client-hints restart), not the server response or front-end."),
        }
        _order = ["delivery", "nav_overhead", "frontend"]
        # map each additive layer to the findings dict that carries its before/after
        _ld = {"delivery": _wv, "frontend": _fe}
        def _have(k):
            if k == "nav_overhead":
                return _bv.get("normal") is not None and _wv.get("normal") is not None
            return _ld.get(k, {}).get("normal") is not None
        if _cause == "broad":
            _mats = [k for k in _order if k in _mat and _have(k)]
            _body = "; ".join(_phrase(k) for k in _mats) if _mats else (
                _phrase("delivery") if _have("delivery") else _phrase("frontend"))
            facts["component_cause"] = ("The rise spans multiple layers rather than one: " + _body +
                                        " — a broad slowdown, so no single layer is the whole story.")
        elif _have(_cause):
            _s = "The rise is mainly in " + _phrase(_cause) + "."
            _secs = [k for k in _order if k != _cause and k in _mat and _have(k)]
            if _secs:
                _clause = "; ".join(_sec(k) for k in _secs)
                _clause = _clause[0].upper() + _clause[1:]
                _s += " " + _clause + (" — a smaller, secondary contributor."
                                       if len(_secs) == 1 else " — smaller, secondary contributors.")
            _tt = _tail.get(_cause, "")
            if _cause == "nav_overhead" and _uno.get("delta") is not None and _uno["delta"] >= _floor:
                _tt = ("Unattributed nav overhead (UNO) is elevated, which points at audience/navigation "
                       "factors (lower-end devices, external or missing referrers, more landing entries) "
                       "rather than the site's own front-end code.")
            if _tt:
                _s += " " + _tt
            facts["component_cause"] = _s
    h = findings.get("headline", {})
    if h.get("transition_sentence"):
        facts["headline"] = h["transition_sentence"]

    # v6.8: decompose the SAME statistic the report leads with (p75). The
    # previous mean-based sentence quoted a different figure (56.1 ms) next to
    # the p75 headline (174 ms) and read like a contradiction.
    d = findings.get("decomposition") or {}
    if d.get("total_delta_ms") is not None:
        _tot, _stat = d["total_delta_ms"], d.get("stat", "p75")
        _mix, _win = d.get("mix_effect_ms", 0), d.get("within_effect_ms", 0)
        # v6.9.27 (#2): word the mix/within clauses from each component's OWN SIGN, not
        # from the overall direction. A negative mix is a shift toward FASTER (lighter)
        # mixes that lowered the metric — the old text hardcoded "toward slower mixes"
        # and so printed "-3 ms ... toward slower mixes", contradicting its own number.
        # Keep the SIGNED value in the text: the validator skips any value <= 15 (which
        # covers every negative), so a signed token always binds, whereas abs() of a
        # large negative (e.g. -60) would not be whitelisted. Order by magnitude so the
        # dominant component leads (replaces the old "only"/"larger part" emphasis,
        # which assumed both components were positive and additive).
        def _mix_clause(mx):
            _dir = ("toward slower page/device/traffic-type mixes" if mx >= 0
                    else "toward faster (lighter) page/device/traffic-type mixes")
            return f"a shift in traffic composition {_dir} contributed {fmt_ms(mx)}"
        def _win_clause(wn):
            _what = ("segments genuinely slowing on their own" if wn >= 0
                     else "segments improving on their own")
            return f"{_what} contributed {fmt_ms(wn)} (holding that mix constant)"
        _clauses = sorted(
            [(abs(_win), _win_clause(_win)), (abs(_mix), _mix_clause(_mix))],
            key=lambda t: t[0], reverse=True)
        _body = ", and ".join(c for _, c in _clauses)
        if _tot >= 0:
            facts["decomposition"] = (
                f"Across all traffic, of the {fmt_ms(_tot)} {_stat} increase, {_body}; these two "
                f"contributions add up to the whole change.")
        else:
            # v6.9.6: negative total = improvement; never call it an "increase".
            facts["decomposition"] = (
                f"Across all traffic, the {_stat} change of {fmt_ms(_tot)} is a net improvement: "
                f"{_body}; these two contributions add up to the whole change.")
        # v6.9.8: surface the reweighting's common support so the split's
        # reliability is visible. A low value means much anomaly traffic has no
        # matching normal-window segment to reweight against, weakening the split.
        _supp = d.get("common_support_pct")
        if _supp is not None:
            if _supp >= 90:
                facts["decomposition_support"] = (
                    f"This split is well-supported: {fmt_pct(_supp)} of anomaly-window records have a "
                    f"matching normal-window segment to reweight against.")
            else:
                facts["decomposition_support"] = (
                    f"Read this split with caution: only {fmt_pct(_supp)} of anomaly-window records "
                    f"have a matching normal-window segment to reweight against, so part of the change "
                    f"cannot be cleanly split into mix vs own change.")

    # v6.9.9: when a new/unbaselined segment dominates a focus page type, the
    # DFL cannot reweight it and its heavy load leaks into the "own change"
    # (within) component — so that figure is an upper bound, not confirmed
    # slowdown. Number-free, so it never trips the numeric validators.
    if findings.get("traffic_source_suspect"):
        facts["decomposition_caveat"] = (
            "Part of the 'own change' component may be new, unbaselined traffic that cannot be "
            "reweighted rather than the page slowing on its own; treat the genuine-slowdown share "
            "as an upper bound until the traffic source is verified.")

    # v6.9.34 (#10a): when an unbaselined influx explains the change, state the HONEST
    # isp/country-level split (the complement reweight — see influx_decomposition) and
    # name the surge segments. All numbers live in findings["influx"] so collect_numbers
    # whitelists them; no bare percentage (v6.9.11). On a reclassify this REPLACES the
    # page/device decomposition fact (whose "genuine slowing contributed X" is the
    # artifact) and drops its off-axis common-support line; on a caveat it is added
    # alongside. Consumers that would weld a sub-layer cause (segment_concentration,
    # component_cause) are suppressed in build_section_facts when primary_cause=influx.
    _ix = findings.get("influx") or {}
    if _ix.get("gate") in ("reclassify", "caveat"):
        _dw = {"isp": "network", "country": "region"}.get(_ix["dim"], _ix["dim"])
        _top = ", ".join(_ix.get("unbaselined_top", [])[:3]) or "new segments"
        facts["influx"] = (
            f"Most of the change is a traffic-composition shift at the {_dw} level: reweighting "
            f"the anomaly window to the normal {_dw} mix brings the metric back to "
            f"{fmt_ms(_ix['q_counterfactual'])} (from {fmt_ms(_ix['q_anomaly'])}). Of the "
            f"{fmt_ms(_ix['total_delta_ms'])} change, {fmt_ms(_ix['mix_effect_ms'])} is this surge of "
            f"new / low-baseline {_dw} traffic (led by {_top}) and only {fmt_ms(_ix['within_effect_ms'])} "
            f"is a genuine slowdown at the normal mix. A large low-baseline influx from hosting / "
            f"datacenter networks is often non-human (bots, scrapers, synthetic monitoring, or "
            f"paid-ad clicks) — verify the source before treating it as a site regression.")
        if _ix.get("gate") == "reclassify":
            facts["decomposition"] = facts["influx"]
            facts.pop("decomposition_support", None)

    # v6.9.1 FIX: only assert a "new-visitor" audience shift when the
    # new_visitor_influx signal actually fired. Previously this sentence was
    # emitted unconditionally and hardcoded "more first-time visitors", so on
    # windows where session-entry share FELL (and the flag was False) the report
    # still claimed more first-time visitors — contradicting its own numbers.
    b = findings.get("behavior") or {}
    n, a = b.get("normal") or {}, b.get("anomaly") or {}
    if n.get("landing_share_pct") is not None and a.get("landing_share_pct") is not None:
        if b.get("new_visitor_influx"):
            # v6.9.28 (#3): cite only the sub-indicators that actually point TOWARD
            # more first-time visitors — session-entry share RISING and/or browser
            # cache hit rate FALLING. The new_visitor_influx flag can fire on 2 of 3
            # signals (e.g. session-entry + referrer) while the cache rate ROSE; the
            # old text then printed a rising cache rate right before "an indicator of
            # more first-time visitors", contradicting its own number. Drop any clause
            # whose direction runs counter to the claim. Numbers stay findings-sourced
            # so they bind; the direction words ("rose"/"fell") match their signs.
            # v6.9.1: these figures are computed on the FOCUS section when scoped —
            # keep the scope label so they are not mistaken for sitewide values.
            scope_seg = b.get("scope")
            scoped = bool(scope_seg and scope_seg != "overall")
            scope_prefix = f"Within {page_token(scope_seg)}, " if scoped else ""
            _supp = []
            _ls_n_v, _ls_a_v = n.get("landing_share_pct"), a.get("landing_share_pct")
            if _ls_n_v is not None and _ls_a_v is not None and _ls_a_v - _ls_n_v > 0:
                _supp.append(f"session-entry page views rose from {fmt_pct(_ls_n_v)} to {fmt_pct(_ls_a_v)}")
            _cr_n_v, _cr_a_v = n.get("client_cacherate_median"), a.get("client_cacherate_median")
            if _cr_n_v is not None and _cr_a_v is not None and _cr_a_v < _cr_n_v:
                _supp.append(f"the median browser cache hit rate fell from {fmt_pct(_cr_n_v)} to {fmt_pct(_cr_a_v)}")
            if _supp:
                _body = _supp[0] + "".join(f", and {s}" for s in _supp[1:])
                _body = (scope_prefix + _body) if scope_prefix else (_body[0].upper() + _body[1:])
                facts["audience"] = (
                    f"{_body} — an indicator of more first-time visitors, not a cause of the slowdown.")
            else:
                # the flag fired on signals not shown here (e.g. a drop in referred
                # traffic); state the conclusion without a counter-directional number.
                facts["audience"] = (
                    f"{scope_prefix}audience-mix signals (such as a drop in referred traffic) point to "
                    f"more first-time visitors, not a cause of the slowdown." if scope_prefix else
                    "Audience-mix signals (such as a drop in referred traffic) point to more first-time "
                    "visitors, not a cause of the slowdown.")
        elif not (findings.get("focus_breakdown")):
            # signal did not fire AND no sub-segment composition shift → state
            # plainly that audience mix is not a factor. (When focus_breakdown is
            # present, composition IS the story — see the focus_growth fact — so
            # this "not a factor" line would contradict it and is suppressed.)
            facts["audience_stable"] = (
                "Audience-mix signals (session-entry share and browser cache rate) were "
                "essentially unchanged between the windows, so audience composition is "
                "not a factor in this change.")

    # v6.9.2: name the audience/device sub-segments that drove the focus section's
    # rise (e.g. more paid-media, lower-memory, or India traffic on a heavy page),
    # so the report explains WHERE the growth came from instead of only that the
    # page group grew.
    fb = findings.get("focus_breakdown") or []
    foc = (findings.get("segments") or {}).get("focus") or {}
    if fb and foc.get("segment"):
        parts = ", ".join(
            f"{bi['human_label']} ({fmt_pct(bi['share_normal_pct'])} to "
            f"{fmt_pct(bi['share_anomaly_pct'])} of that page type)" for bi in fb)
        abbr = (findings.get("meta") or {}).get("metric_abbrev", "TBT")
        # v6.9.14 (P1): the sub-segment breakdown DESCRIBES where this page's own
        # traffic moved; the genuine-vs-mix VERDICT belongs only to the per-focus
        # DFL split (the SAME signal the section role reads). So this line must
        # agree with that role, never contradict it: read genuine_regression /
        # genuine_regression_suppressed rather than re-deriving a verdict from the
        # sub-segment shift alone. When the split found a genuine self-slowdown,
        # the sub-segment shift is a contributor ON TOP of it (this also covers
        # the ~40-60 case: it says the page slowed AND the mix moved), not an
        # alternative that "explains it away".
        if foc.get("genuine_regression_suppressed"):
            facts["focus_growth"] = (
                f"Within {page_token(foc['segment'])}, traffic shifted toward higher-{abbr} "
                f"sub-segments ({parts}); combined with unbaselined new traffic this makes the "
                f"page's own slowdown hard to confirm — see the traffic-source note.")
        elif foc.get("genuine_regression"):
            facts["focus_growth"] = (
                f"Within {page_token(foc['segment'])}, traffic also shifted toward higher-{abbr} "
                f"sub-segments ({parts}), which adds to its rise; but holding this page's internal "
                f"mix constant it still slowed genuinely, so the sub-segment shift is a contributor, "
                f"not the whole story.")
        else:
            facts["focus_growth"] = (
                f"Within {page_token(foc['segment'])}, the growth is concentrated in {parts} — "
                f"all higher-{abbr} sub-segments, so the rise reflects a shift toward slower "
                f"traffic on that page type rather than the page itself slowing down.")

    # v6.9.1 improvement: absolute-severity context. The delta can be small while
    # the baseline is already catastrophic (e.g. TBT p75 far past the 'poor' band).
    # Number-free so it never trips the numeric validators.
    meta = findings.get("meta") or {}
    hl = findings.get("headline") or {}
    metric_name = meta.get("metric")
    r_norm, r_anom = hl.get("rating_normal"), hl.get("rating_anomaly")
    if metric_name and r_anom == "poor":
        if r_norm == "poor":
            facts["severity_context"] = (
                f"Both windows already rate 'poor' for {metric_name}, so its level is a "
                f"chronic baseline issue well above the acceptable range — this window's "
                f"change sits on top of an already-poor baseline.")
        else:
            facts["severity_context"] = (
                f"{metric_name} crossed into the 'poor' range in the anomaly window, "
                f"pushing it past the acceptable threshold rather than staying healthy.")

    # v6.9.1 improvement: for main-thread metrics with a genuine self-regression
    # and clean delivery, point responsibility client-side (JS / third-party tags)
    # so the reader is not left looking at the network. Number-free.
    prof = meta.get("profile")
    within = (findings.get("within_regression") or {}).get("within_regression")
    deliv = (findings.get("delivery") or {}).get("verdict")
    if prof == "tbt" and within and deliv == "clean":
        facts["client_side"] = (
            "With CDN and origin delivery clean, the added blocking time originates "
            "client-side — main-thread JavaScript and third-party tags on the affected "
            "section — rather than in network delivery.")

    # v6.9.11: is the SITE-WIDE own-change (within) material? A focus can genuinely
    # regress while the site-wide within nets to ~0 (other page types offset it).
    # When that happens we keep the focus's genuine finding but RECONCILE the scope
    # and soften the "investigate directly" tone — otherwise the headline
    # ("within -52 ms, no genuine slowdown") and the focus line contradict.
    _within_mat_global = bool((findings.get("materiality") or {}).get("within_material"))
    # v6.9.20 (Gate C): do the NAMED focus pages actually explain the sitewide
    # change? coverage removes them and re-measures the residual; if they explain
    # <= ~15%, they moved internally but are NOT the driver — demote the
    # "investigate directly" framing so it does not contradict the coverage note.
    _cov_c = findings.get("coverage") or {}
    _explains_little = (_cov_c.get("coverage_ratio") is not None
                        and _cov_c.get("coverage_ratio") <= 0.15)
    for r in (findings.get("segments", {}).get("focus_list") or []):
        # v6.9.4: base the role on the composition-controlled split, not the raw
        # p75 delta. `genuine_regression` is True only when the section genuinely
        # slowed holding its OWN internal traffic mix constant — so a rise driven
        # by an internal shift (e.g. more India / paid traffic inside it) reads as
        # a mix effect, matching the sub-segment breakdown that follows.
        gained, genuine = r.get("gained_share"), r.get("genuine_regression")
        _ov = r.get("new_traffic_overlap") or {}
        # v6.9.21 (#3): describe the ACTUAL share direction from the measured delta,
        # never assume "fell" because gained_share (>= MIN_SHARE_PP) is False — a
        # small RISE below that threshold was being wrongly called a fall.
        _sd = r.get("share_delta_pp")
        _sdir = ("fell" if (_sd is not None and _sd < -0.5)
                 else "rose slightly" if (_sd is not None and _sd > 0.5)
                 else "held roughly steady")
        if r.get("genuine_regression_suppressed"):
            # v6.9.9: a new, unbaselined segment dominates this page's anomaly
            # traffic, so an apparent self-slowdown here cannot be confirmed.
            role = (f" — but a surge of new, unbaselined traffic ({_ov.get('label')} now "
                    f"{fmt_pct(_ov.get('focus_anom_share_pct', 0))} of this page's anomaly "
                    f"traffic) cannot be reweighted, so an apparent self-slowdown here is "
                    f"unconfirmed; verify the traffic source before treating it as a code regression.")
        elif genuine and _explains_little:
            # v6.9.20 (Gate C): it slowed on its own, but coverage shows the named
            # pages barely explain the sitewide change — demote, don't say "investigate
            # directly" (that would contradict the coverage note and the broad story).
            role = (" — it slowed on its own, but removing it barely changes the site-wide "
                    "p75, so this is part of the broad, site-wide change rather than a distinct "
                    "page-level issue to chase.")
        elif genuine and gained and not _within_mat_global:
            role = (" — it grew its share AND its own p75 also rose; site-wide, though, "
                    "other page types' improvements offset this so the net own-change is "
                    "negligible, so treat the local rise as a smaller, secondary signal.")
        elif genuine and gained:
            role = (" — it grew its share AND, holding its own internal traffic mix "
                    "constant, still slowed genuinely; investigate both.")
        elif genuine and not _within_mat_global:
            role = (f" — its own p75 rose while its share {_sdir}; site-wide the net own-change "
                    "is negligible (offset by other page types), so this is a secondary "
                    "signal rather than the main story.")
        elif genuine:
            role = (f" — its share {_sdir}, and holding its own internal mix constant it "
                    "genuinely slowed — a real local regression to investigate directly.")
        elif gained:
            role = (" — its p75 rose mainly because it drew more of its own slower "
                    "traffic (a shift in its internal country/device/traffic mix), not "
                    "because the page itself slowed down.")
        else:
            role = (" — holding its own internal mix constant it did not genuinely slow "
                    "down; the p75 move reflects a shift in its internal traffic mix.")
        # v6.9.13: a page that slowed on its own with a >= 5pp rise in its own
        # origin share — surface that offload move (own sentence keeps the pct
        # values away from the ms number-binding on the p75 clause).
        _os = r.get("origin_share")
        _os_txt = ""
        if r.get("self_regressed") and _os and _os["delta"] >= 5:
            _os_txt = (f" Its own origin traffic share rose from {fmt_pct(_os['normal'])} to "
                       f"{fmt_pct(_os['anomaly'])} ({_os['delta']:+g}pp) in the same window.")
        # v6.9.14: collapse equal-endpoint clauses to a single value (a
        # self-regressed page can hold its traffic share, giving "from 2.2% to
        # 2.2%") so the pre-written fact never trips our degenerate-comparison
        # gate and deadlocks the LLM loop.
        _sh_n,_sh_a=fmt_pct(r['share_normal_pct']),fmt_pct(r['share_anomaly_pct'])
        _p_n,_p_a=fmt_ms(r['p75_normal']),fmt_ms(r['p75_anomaly'])
        _share_clause=(f"held at {_sh_n} of traffic" if _sh_n==_sh_a
                       else f"moved from {_sh_n} to {_sh_a} of traffic")
        _p75_clause=(f"unchanged at {_p_n}" if _p_n==_p_a
                     else f"going from {_p_n} to {_p_a}")
        facts[f"section::{r['segment']}"] = (
            f"{page_token(r['segment'])} {_share_clause}, with its own p75 "
            f"{_p75_clause}{role}{_os_txt}")

    # v6.9.5: for a genuinely-regressed page type, did the PAGE get heavier
    # (content/third-party) or stay the same weight (execution/infra)?
    for r in (findings.get("segments", {}).get("focus_list") or []):
        rp = r.get("resource_probe")
        if not (r.get("genuine_regression") and rp):
            continue
        rc = rp.get("requestcount")
        rc_txt = (f" (request count {fmt_num(rc['normal_median'])} to {fmt_num(rc['anomaly_median'])})"
                  if rc else "")
        if rp.get("heavier"):
            exceeded = rp.get("exceeded") or []
            detail = resource_change_phrase(rp, exceeded)
            facts[f"resource::{r['segment']}"] = (
                f"{page_token(r['segment'])} also got heavier in the anomaly window — {detail} "
                f"crossed the change threshold, so a content or third-party change is the likely "
                f"cause; compare the resource waterfall between the two windows.")
        else:
            # v6.9.14 (P4): "not heavier" includes "materially lighter" — don't call
            # a big request-count drop "essentially the same page weight".
            _fell, _n, _a = _reqcount_fell(rp)
            if _fell:
                facts[f"resource::{r['segment']}"] = (
                    f"{page_token(r['segment'])} did not get heavier — its request count actually fell "
                    f"from {fmt_num(_n)} to {fmt_num(_a)} — so its slowdown points to execution/"
                    f"infrastructure (main-thread work or third-party scripts), not added page content.")
            else:
                facts[f"resource::{r['segment']}"] = (
                    f"{page_token(r['segment'])} carried essentially the same page weight{rc_txt}, so "
                    f"its slowdown points to execution/infrastructure (main-thread work or third-party "
                    f"scripts), not added page content.")

    # v6.9.5: a new / surging traffic segment with no baseline (e.g. a cloud-ISP
    # burst) — its impact can be mistaken for a per-page slowdown. v6.9.9: only
    # 'unbaselined' segments get this wording (the notable-shift ones DO have a
    # baseline, so "no normal-window comparison" would be false for them).
    ns = findings.get("new_segments") or []
    unbaselined = [s for s in ns if s.get("surge_kind") == "unbaselined"]
    notable = [s for s in ns if s.get("surge_kind") == "notable_shift"]
    if unbaselined:
        top = unbaselined[0]
        more = f", plus {len(unbaselined) - 1} other new segment(s)" if len(unbaselined) > 1 else ""
        facts["new_segment"] = (
            f"A new or surging traffic segment appeared with little baseline: {top['human_label']} "
            f"went from {fmt_pct(top['normal_share_pct'])} to {fmt_pct(top['anomaly_share_pct'])} of "
            f"traffic{more}. New traffic has no normal-window comparison, so its (often slower) load "
            f"can be mistaken for a page slowdown — verify whether this influx is expected.")
    # v6.9.9: a LARGE absolute audience shift that DOES have a baseline (missed by
    # the 5x surge test, e.g. US 17.5% -> 31.7%). Named for the reader; the
    # baseline wording above deliberately does NOT apply.
    if notable:
        top = notable[0]
        more = f", plus {len(notable) - 1} other large shift(s)" if len(notable) > 1 else ""
        # v6.9.11: direction-aware. In an IMPROVED window the big shift is the
        # LIGHTER/faster traffic that PULLED THE METRIC DOWN — not the problem — so
        # "coincides with the affected page type" would be backwards.
        _improved = (findings.get("headline") or {}).get("delta_ms", 0) < 0
        if _improved:
            facts["notable_shift"] = (
                f"Sitewide, {top['human_label']} grew sharply, from {fmt_pct(top['normal_share_pct'])} "
                f"to {fmt_pct(top['anomaly_share_pct'])} of traffic{more} — a large shift toward "
                f"this lighter/faster traffic, which is what pulled the overall metric down (a "
                f"composition effect that may reverse when the mix normalizes).")
        else:
            facts["notable_shift"] = (
                f"Sitewide, {top['human_label']} grew sharply, from {fmt_pct(top['normal_share_pct'])} "
                f"to {fmt_pct(top['anomaly_share_pct'])} of traffic{more} — a large audience shift; "
                f"check whether it drove the change on the affected page types.")

    c = findings.get("coverage") or {}
    if c.get("coverage_ratio") is not None:
        # v6.9.8: coverage is a page-TYPE-level lens (leave-out of the identified
        # page types), DISTINCT from the all-traffic mix/within split above. When
        # it is low the remainder is NOT "unexplained" — the mix/within split
        # already accounts for the whole change; it is simply a broad shift the
        # page-type view cannot localise. Say that, instead of "unaccounted for".
        residual = c.get("residual_p75_delta")
        cov_ratio = c.get("coverage_ratio", 0)
        if cov_ratio >= 0.95 and residual is not None:
            facts["coverage"] = (
                f"At the page-type level, removing the identified page types leaves the rest of the "
                f"site essentially flat (residual p75 change of {fmt_ms(residual)}), so they localise "
                f"essentially the whole p75 shift.")
        elif cov_ratio >= 0.70:
            facts["coverage"] = (
                f"At the page-type level, the identified page types account for "
                f"{fmt_ms(c['explained_p75_delta'])} of the {fmt_ms(c['overall_p75_delta'])} p75 "
                f"change; the remaining {fmt_ms(residual)} is spread across other, smaller page types.")
        else:
            facts["coverage"] = (
                f"The named page types localise only {fmt_ms(c['explained_p75_delta'])} of the "
                f"{fmt_ms(c['overall_p75_delta'])} p75 change at the page-type level; the larger "
                f"remaining {fmt_ms(residual)} is not a single missing section but a broad shift "
                f"across many smaller page types and finer sub-segments (country, network, device) — "
                f"consistent with the composition split above.")

    # v6.7: concrete resolution criteria instead of generic monitoring advice.
    # v6.9.12 (Fix #4): make the clear-condition match the verdict. For a
    # delivery_regression the cause is CDN/origin, so the alert clears when the
    # DEGRADED DELIVERY SIGNALS recover — not when a page type's share normalizes.
    fl = findings.get("segments", {}).get("focus_list") or []
    verdict_code = (findings.get("verdict") or {}).get("code")
    _pc = findings.get("primary_cause") or {}
    # v6.9.32: monitoring clears on the RESOLVED cause, not verdict_code. A paint
    # metric whose verdict_code is still 'delivery_regression' but whose resolved
    # cause is front-end must NOT tell the reader to watch CDN/origin signals.
    # v6.9.38 (#10a follow-up): when the resolved cause is an unbaselined influx, the
    # clear-condition is a COMPOSITION one — the alert clears when the surging low-
    # baseline network/region recedes and the mix returns to normal, NOT when a page or
    # segment p75 returns to baseline. The old else-branch anchored a segment p75 (e.g.
    # the Corporate-connection self-regression) or a page share — both the wrong thing to
    # watch for a composition shift, where the per-segment p75 barely moves at the normal
    # mix. Number-free (v6.9.11), so it binds trivially. Must precede the delivery/segment
    # branches (an influx reclassify has is_delivery=False and often a self-regressing seg).
    _ixm = findings.get("influx") or {}
    if _pc.get("layer") == "influx" and _ixm.get("gate") == "reclassify":
        _dwm = {"isp": "network", "country": "region"}.get(_ixm.get("dim"), _ixm.get("dim") or "segment")
        _topm = ", ".join((_ixm.get("unbaselined_top") or [])[:3]) or "the new segments"
        _watch = ("the share of these hosting / datacenter networks"
                  if _ixm.get("dim") == "isp" else f"the share of these surging {_dwm}s")
        facts["monitoring"] = (
            f"Because this is a traffic-composition shift, the alert should clear as the surge of "
            f"new, low-baseline {_dwm} traffic (led by {_topm}) recedes and the {_dwm} mix returns to "
            f"its normal composition. Watch {_watch} — not the page-level p75, which barely moves at "
            f"the normal mix. If the influx persists, confirm whether it is non-human (bots, scrapers, "
            f"synthetic monitoring, or paid-ad clicks) and exclude it from the metric and alert before "
            f"treating the change as a site regression.")
    elif _pc.get("is_delivery"):
        _DELIV_LABELS = {
            "origintime": "origin response time",
            "edgetime": "edge (CDN) response time",
            "cdncacherate": "CDN cache hit rate",
            "origin_traffic_share": "the share of requests hitting origin (offload)",
        }
        metric_name = (findings.get("meta") or {}).get("metric", "the metric")
        issues = (findings.get("delivery") or {}).get("issues") or []
        named = [_DELIV_LABELS.get(i, i) for i in issues]
        if len(named) > 1:
            signals = ", ".join(named[:-1]) + " and " + named[-1]
        elif named:
            signals = named[0]
        else:
            signals = "CDN/origin response time and cache offload"
        facts["monitoring"] = (
            f"The alert should clear as the degraded delivery signals ({signals}) return to "
            f"their normal range; if delivery recovers but {metric_name} stays elevated, "
            f"re-investigate at the page level.")
    else:
        # v6.9.32: anchor the entity the BODY actually leads with. When a segment
        # (device/region/ISP) self-regressed, segment_concentration names it as the
        # concentration, so monitoring must track THAT — not focus_list[0], which on
        # e.g. a main-thread (TBT) rise is a page type that only GREW its share and
        # did not itself slow (the old anchor contradicted the body). Fall back to the
        # primary focus page type when there is no self-regressing segment.
        ssr = findings.get("segment_self_regressions") or []
        if ssr:
            _t = ssr[0]
            _lab, _dw = segment_label_and_word(_t)
            facts["monitoring"] = (
                f"The alert should clear as the {_lab} {_dw} p75 returns toward its baseline of "
                f"{fmt_ms(_t['p75_normal'])}; if it stays near {fmt_ms(_t['p75_anomaly'])}, treat it "
                f"as a genuine regression rather than a passing traffic shift.")
        elif fl:
            r0 = fl[0]
            facts["monitoring"] = (
                f"The alert should clear as {page_token(r0['segment'])} returns toward its "
                f"baseline share of {fmt_pct(r0['share_normal_pct'])} and its p75 back "
                f"toward {fmt_ms(r0['p75_normal'])}; if the share normalizes but the p75 "
                f"stays near {fmt_ms(r0['p75_anomaly'])}, treat it as a genuine regression.")

    # v6.7: scope/impact line for the executive summary.
    # v6.9.6: skip for improved/none/info — "Severity is improved: the change is
    # confined to..." reads as a degradation, which it is not.
    sev = (findings.get("headline") or {}).get("severity")
    if sev and fl and sev not in ("improved", "none", "info"):
        n_sec = len(fl)
        scope = ("one page type" if n_sec == 1 else f"{n_sec} page types")
        # v6.9.11: don't claim the change is "confined … rest unaffected" when
        # coverage says a material remainder is broadly distributed — that
        # contradicts the coverage line. Only claim confinement when coverage is
        # sufficient (the named page types explain the change).
        cov = findings.get("coverage") or {}
        broad = cov.get("coverage_ratio") is not None and not cov.get("sufficient")
        if broad:
            facts["impact"] = (
                f"Severity is {sev}: the change is statistically significant. It is only "
                f"partly localised to {scope}; a further, broad shift affects other, smaller "
                f"page types (see the coverage note).")
        else:
            facts["impact"] = (
                f"Severity is {sev}: the change is statistically significant but confined "
                f"to {scope}, so the rest of the site is unaffected.")
    return facts


def check_degenerate_comparison(report_text, tol=0.01):
    """Catch 'X vs X' / 'from X to X' style claims where both sides are the same
    value — a comparison that carries no information and almost always means the
    model pulled the same field twice (e.g. '79.8% vs 79.8%')."""
    issues = []
    pats = [r"(\d[\d,]*(?:\.\d+)?)\s*%?\s*(?:vs\.?|versus|compared to)\s*(\d[\d,]*(?:\.\d+)?)\s*%?",
            r"from\s+(\d[\d,]*(?:\.\d+)?)\s*%?\s*(?:ms)?\s*to\s+(\d[\d,]*(?:\.\d+)?)\s*%?"]
    for p in pats:
        for m in re.finditer(p, report_text, re.I):
            try:
                a = float(m.group(1).replace(",", "")); b = float(m.group(2).replace(",", ""))
            except ValueError:
                continue
            if abs(a - b) <= tol:
                issues.append(f"degenerate comparison '{m.group(0).strip()}'")
    return sorted(set(issues))


# ====================== v6.3: section completeness ======================
# The v6.2 run passed every gate yet shipped a report missing four of five
# mandated sections: the model turned the narrative_facts keys into headings
# and dropped What Changed / What Did Not Change / Recommended Actions /
# Monitoring Notes — i.e. all the playbook value. Structure is now validated.

REQUIRED_SECTIONS = ["Executive Summary", "What Changed", "What Did Not Change",
                     "Recommended Actions", "Monitoring Notes"]
OPTIONAL_SECTIONS = ["Hypotheses", "Page Types Referenced"]


def report_headings(text):
    return [h.strip() for h in re.findall(r"^##\s*(.+?)\s*:?\s*$", text, re.M)]


def check_section_completeness(text, required=None, expected_optional=None):
    """Verify the mandated sections are all present and flag headings invented
    outside the spec (the narrative_facts-as-headings failure mode)."""
    required = required or REQUIRED_SECTIONS
    expected_optional = expected_optional or OPTIONAL_SECTIONS
    found = [h.lower() for h in report_headings(text)]
    missing = [s for s in required if not any(s.lower() in h for h in found)]
    known = [s.lower() for s in list(required) + list(expected_optional)]
    unexpected = [h for h in report_headings(text)
                  if not any(k in h.lower() for k in known)]
    return {"missing": missing, "unexpected": unexpected,
            "complete": not missing}


def splice_missing_sections(draft, reference, missing):
    """Last-resort repair: copy the missing sections verbatim from the
    deterministic reference report so an incomplete draft never ships."""
    if not missing:
        return draft
    ref_blocks = {}
    parts = re.split(r"^##\s*(.+)$", reference, flags=re.M)
    for i in range(1, len(parts) - 1, 2):
        ref_blocks[parts[i].strip().lower()] = parts[i + 1].rstrip()
    out = draft.rstrip()
    for sec in missing:
        body = ref_blocks.get(sec.lower())
        if body:
            out += f"\n\n## {sec}\n{body.strip()}"
    return out


# ============== v6.3: facts mapped to the section that consumes them ==============
def build_section_facts(findings):
    """Return sentences grouped BY THE SECTION THEY BELONG TO. v6.2 handed the
    model a flat dict whose keys looked like a table of contents, which invited
    it to emit those keys as headings. Grouping makes the intended placement
    explicit: these are sentences to use *inside* the listed sections."""
    flat = build_narrative_facts(findings)
    sec = {"Executive Summary": [], "What Changed": [], "What Did Not Change": [],
           "Monitoring Notes": []}
    if "headline" in flat:
        sec["Executive Summary"].append(flat["headline"])
    # v6.8: once the summary was fed explicit sentences the model stopped adding
    # the verdict narrative, leaving a summary that stated the number but not the
    # reason. Supply the verdict explicitly.
    verdict_sentence = (findings.get("verdict") or {}).get("sentence")
    if verdict_sentence:
        sec["Executive Summary"].append(verdict_sentence)
    if "severity_context" in flat:
        sec["Executive Summary"].append(flat["severity_context"])
    if "impact" in flat:
        sec["Executive Summary"].append(flat["impact"])
    # v6.9.26 (#1): no_action means the sitewide change was below the actionable
    # threshold. Lead What Changed with that framing so the movers below read as
    # monitoring items, not a confirmed regression.
    if (findings.get("verdict") or {}).get("code") == "no_action":
        sec["What Changed"].append(
            "The sitewide change did not reach the actionable threshold for this metric, so the "
            "verdict is no action. The items below are the largest movers in the window, shown for "
            "monitoring rather than as a confirmed regression.")
    # v6.9.34 (#10a): when the change is reclassified as an unbaselined influx, LEAD
    # What Changed with the honest composition split and SUPPRESS the sub-layer claims
    # (segment_concentration, component_cause, delivery evidence) — the whole change is
    # a composition artifact, so welding "front-end dominant" or "Desktop self-slowdown"
    # onto it would recreate the contradiction primary_cause is meant to prevent.
    _influx_reclass = (((findings.get("primary_cause") or {}).get("layer")) == "influx")
    if _influx_reclass and "influx" in flat:
        sec["What Changed"].append(flat["influx"])
    # v6.9.16 (Gap 3): a segment (region/ISP/device) that regressed on its own —
    # even with flat/falling traffic — leads What Changed as the concentration.
    if not _influx_reclass and "segment_concentration" in flat:
        sec["What Changed"].append(flat["segment_concentration"])
    # v6.9.17 (Gap 2): which layer the rise lives in (delivery/backend/frontend).
    if not _influx_reclass and "component_cause" in flat:
        sec["What Changed"].append(flat["component_cause"])
    for key, sentence in flat.items():
        if key.startswith("section::"):
            sec["What Changed"].append(sentence)
    # v6.9.13: for a delivery_regression, show the actual CDN/origin numbers that
    # drove the verdict (origin/edge time, offload) — previously named but never
    # quantified anywhere in the report.
    _dev = None if _influx_reclass else delivery_evidence_line(findings)
    if _dev:
        sec["What Changed"].append(_dev)
    # On a reclassify the influx fact already carries the decomposition split (it
    # replaced facts["decomposition"]); skip those keys so it is not duplicated.
    _wc_keys = (("focus_growth", "new_segment", "notable_shift", "audience", "client_side", "coverage")
                if _influx_reclass else
                ("focus_growth", "new_segment", "notable_shift", "influx", "decomposition",
                 "decomposition_support", "decomposition_caveat", "audience", "client_side", "coverage"))
    for key in _wc_keys:
        if key in flat:
            sec["What Changed"].append(flat[key])
    for key, sentence in flat.items():
        if key.startswith("resource::"):
            sec["What Changed"].append(sentence)

    if "monitoring" in flat:
        sec["Monitoring Notes"] = [flat["monitoring"]]

    if "audience_stable" in flat:
        sec["What Did Not Change"].append(flat["audience_stable"])
    delivery = findings.get("delivery") or {}
    has_cdn = "cdncacherate" in (delivery.get("metrics") or {})
    _pc = findings.get("primary_cause") or {}          # v6.9.32: resolved once, read below
    delivery_relevant = bool(findings.get("delivery_relevant", True))
    metric_name = (findings.get("meta") or {}).get("metric", "this metric")
    # v6.9.1: the CDN cache hit rate is beacon-derived, not the CDN's own figure —
    # add a reference-only caveat wherever it informed the delivery assessment.
    cdn_caveat = ("The CDN cache hit rate here is derived from client beacons and may "
                  "differ from the actual cache hit rate reported by the CDN; use it for "
                  "reference only.")
    # v6.9.11: for a metric where delivery is NOT a mechanism (TBT), never let the
    # delivery layer be surfaced as clean/degraded — it produced a contradictory
    # "no regression, though degraded" line. State plainly it is not a driver.
    if not delivery_relevant:
        if delivery.get("verdict") == "degraded":
            sec["What Did Not Change"].append(
                f"Delivery-layer metrics (CDN/origin) moved in the anomaly window, but "
                f"{metric_name} is a main-thread metric, so delivery is not a driver of this change.")
    elif delivery.get("verdict") == "clean":
        sec["What Did Not Change"].append(
            "CDN and origin delivery metrics show no regression in the anomaly window.")
        if has_cdn:
            sec["What Did Not Change"].append(cdn_caveat)
    elif delivery.get("verdict") == "degraded" and not _pc.get("is_delivery"):
        # v6.9.32: delivery metrics moved but are NOT the resolved primary cause. Say so
        # honestly. This is also where the offload -> edge/origin-time coupling is framed:
        # a RISING origin share mechanically lifts the blended response time (more requests
        # served by the slower origin), so it reads as a content-side symptom, not an
        # independent CDN/origin regression. Number-free -> validator-safe.
        _pcl = _pc.get("layer")
        _layer_phrase = {"frontend": "front-end rendering is the dominant layer here",
                         "nav_overhead": "pre-request overhead is the dominant layer here",
                         "backend": "pre-request overhead is the dominant layer here",
                         "broad": "the rise spans several layers, not delivery alone"}.get(
                             _pcl, "delivery is not the dominant layer here")
        sec["What Did Not Change"].append(
            f"CDN and origin response-time metrics did move in the anomaly window, but {_layer_phrase}; "
            "the rise in origin traffic (cache offload dropping) is most consistent with pages getting "
            "heavier, i.e. a content-side effect, rather than an independent CDN/origin regression.")
    elif has_cdn and "cdncacherate" in (delivery.get("issues") or []):
        sec.setdefault("What Changed", []).append(cdn_caveat)
    loc = findings.get("localization") or {}
    if loc.get("localized") and loc.get("excluded_p75"):
        e = loc["excluded_p75"]
        # v6.9.14: when the excluded p75 is unchanged both windows format to the
        # same value; state it once ("held steady at X") rather than "moving from
        # X to X", which our own degenerate-comparison gate rejects.
        _e0,_e1=fmt_ms(e[0]),fmt_ms(e[1])
        if _e0==_e1:
            sec["What Did Not Change"].append(
                f"Excluding the focus section, sitewide p75 held steady at {_e0}.")
        else:
            direction = "improved slightly" if e[1] < e[0] else "held steady"
            sec["What Did Not Change"].append(
                f"Excluding the focus section, sitewide p75 {direction}, moving from {_e0} to {_e1}.")
    else:
        # v6.9.11 (Fix E): when localization did not already state the rest-of-site
        # behaviour, state it from the coverage residual. Otherwise "What Did Not
        # Change" can be empty and the model improvises a line like "no segments
        # outside the focus improved" — which contradicts a negative residual
        # (the rest of the site DID improve). Number-free, so validator-safe.
        resid = (findings.get("coverage") or {}).get("residual_p75_delta")
        if resid is not None:
            if resid < -1:
                sec["What Did Not Change"].append(
                    "Outside the identified page types, the rest of the site did not worsen — "
                    "on balance it improved.")
            elif resid <= 1:
                sec["What Did Not Change"].append(
                    "Outside the identified page types, the rest of the site held roughly steady.")

    # v6.9.12 (Fix #1): "What Did Not Change" is a required section, so an empty
    # one renders as a bare header. When nothing above populated it — e.g. a broad,
    # delivery-related regression where the rest of the site ALSO rose (positive
    # residual, which Fix E deliberately leaves silent) — add one honest,
    # number-free line so the section is never empty.
    if not sec["What Did Not Change"]:
        deliv = (findings.get("delivery") or {}).get("verdict")
        cov = findings.get("coverage") or {}
        broad = cov.get("coverage_ratio") is not None and not cov.get("sufficient")
        # v6.9.14 (P3): don't claim delivery "spared no specific area" when the
        # report has named genuine per-page regressions — that contradicts them.
        genuine_focus = any(r.get("genuine_regression")
                            for r in (findings.get("segments", {}).get("focus_list") or []))
        # v6.9.26 (#1): under a no_action verdict the fallback must not assert a
        # delivery regression. State the no-confirmation fact, which genuinely belongs
        # in What Did Not Change.
        if (findings.get("verdict") or {}).get("code") == "no_action":
            sec["What Did Not Change"].append(
                "The sitewide change stayed below the actionable threshold, so no layer was confirmed "
                "as a regression in this window.")
        elif (deliv == "degraded" and bool(findings.get("delivery_relevant", True))
              and _pc.get("is_delivery")):
            # v6.9.32: only claim "delivery slowed broadly" when delivery is the RESOLVED
            # primary cause. Otherwise (front-end/nav_overhead dominant) the degraded-delivery
            # branch above already stated the honest non-delivery line, so this fallback must
            # not re-assert a delivery regression and contradict it.
            if genuine_focus:
                sec["What Did Not Change"].append(
                    "No specific area was spared: the delivery layer (CDN/origin) slowed broadly, "
                    "and the named page types slowed further on their own on top of that.")
            else:
                sec["What Did Not Change"].append(
                    "This regression sits in the delivery layer (CDN/origin), which affects page types "
                    "broadly rather than sparing a specific area.")
        elif broad:
            sec["What Did Not Change"].append(
                "The change is broadly distributed across many small page types rather than confined "
                "to a few, so there is no distinct unaffected area to call out.")
        else:
            sec["What Did Not Change"].append(
                "The remaining movement is spread thinly across smaller page types, with no distinct "
                "unaffected area to highlight.")
    return {k: v for k, v in sec.items() if v}


# ====================== v6.7: customer-facing number formatting ======================
# Raw findings values read as machine output ("2806.0ms", "22.39%"). These
# helpers keep the VALUE identical (so the validators still match within their
# 0.51 tolerance) while presenting it the way a reader expects.
def fmt_ms(v):
    v = float(v)
    return f"{v:,.0f} ms" if abs(v - round(v)) < 0.05 else f"{v:,.1f} ms"

def fmt_pct(v):
    v = float(v)
    return f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"

_DELIV_EVIDENCE_LABELS = {
    "origintime": "origin response time",
    "edgetime": "edge (CDN) response time",
    "cdncacherate": "CDN cache hit rate",
    "origin_traffic_share_pct": "origin traffic share (offload)",
}

def delivery_evidence_line(findings):
    """v6.9.13: for a delivery_regression, surface the actual CDN/origin numbers
    (normal -> anomaly) as 'What Changed' sub-line(s). These signals drive the
    verdict but were previously never printed — only named qualitatively — so a
    real move like origin offload dropping (origin traffic share rising) stayed
    invisible. Shows every degraded response-time metric PLUS origin traffic
    share always (the offload shift is the key delivery diagnostic, worth showing
    even when it did not itself cross the flag threshold). Returns "" when the
    verdict is not a delivery regression or no delivery numbers are available.

    All values (p75 for response times, v6.9.24) and deltas come straight from
    findings.delivery.metrics, so they are already in the number whitelist
    (collect_numbers walks findings). The
    response-time and offload halves are emitted as SEPARATE sentences on
    purpose: the number-binding validator triggers on the words 'share'/'traffic'
    /'cache', so a millisecond value must never share a sentence with them. The
    response-time sentence carries no trigger word (its numbers are skipped by the
    binding check), and the offload sentence carries only percentage values that
    legitimately bind to 'share'/'cache'."""
    if (findings.get("verdict") or {}).get("code") != "delivery_regression":
        return ""
    metrics = (findings.get("delivery") or {}).get("metrics") or {}
    issues = set((findings.get("delivery") or {}).get("issues") or [])
    time_clauses = []
    for m in ("origintime", "edgetime"):
        v = metrics.get(m)
        if v and m in issues:
            n, a = v["normal"], v["anomaly"]
            d = v.get("delta", round(a - n, 1))
            time_clauses.append(f"{_DELIV_EVIDENCE_LABELS[m]} {fmt_ms(n)} → {fmt_ms(a)} ({d:+g} ms)")
    # Offload only. cdncacherate is deliberately excluded: it is beacon-derived
    # and unreliable (values can be nonsensical, e.g. >100%), and the user asked
    # specifically for origin/edge time and the origin (offload) ratio. The CDN
    # cache caveat is still handled by the existing cdn_caveat lines elsewhere.
    v = metrics.get("origin_traffic_share_pct")
    offload_sentence = ""
    if v:
        n, a = v["normal"], v["anomaly"]
        d = v.get("delta", round(a - n, 1))
        # v6.9.14 (P6): a FALLING origin share in a delivery regression reads like
        # good news (offload improved) next to a bad verdict — clarify that the
        # slowdown is in per-request response time, not in more origin traffic.
        _clar = (" — offload actually improved (fewer requests hit origin); the delivery "
                 "slowdown is in per-request response time, not more origin traffic" if d < 0 else "")
        # Plain 'origin traffic share' — no repeated '(offload)' tag.
        offload_sentence = (f"Origin traffic share (normal → anomaly): "
                            f"{fmt_pct(n)} → {fmt_pct(a)} ({d:+g}pp){_clar}.")
    # v6.9.32 (P1): a RISING origin share mechanically lifts the blended edge/origin
    # response time (more requests served by the slower origin). Under a non-delivery
    # resolved cause these delivery numbers are a downstream symptom of heavier pages,
    # not an independent CDN/origin regression — say so. Number-free -> validator-safe.
    _pc = findings.get("primary_cause") or {}
    if offload_sentence and v and (v.get("delta") or 0) > 0 and not _pc.get("is_delivery"):
        offload_sentence += (" This offload drop (more requests reaching origin) by itself raises the "
                             "blended edge/origin response time, so it is most consistent with pages "
                             "getting heavier rather than an independent CDN/origin regression.")
    parts = []
    if time_clauses:
        parts.append("Delivery evidence — response times (normal → anomaly): "
                     + "; ".join(time_clauses) + ".")
    if offload_sentence:
        parts.append(offload_sentence)
    return " ".join(parts)

def fmt_num(v):
    v = float(v)
    return f"{v:,.0f}" if abs(v - round(v)) < 0.05 else f"{v:,.1f}"



# ========================================================================
# Cell 4b — LLM-enhancement layer: Akamai playbook, hypotheses, critic, scope guard (v6.9)
"""v5 LLM-enhancement layer.

Adds, on top of the deterministic findings pipeline:
  1. Playbook-grounded recommendations — Akamai-lever remediation actions
     selected by matching findings signals to a structured playbook, so the
     LLM specifies concrete, in-scope actions instead of generic advice.
  2. Critic pass — a second LLM call that audits the draft against the
     findings (numbers, symptom/cause discipline, verdict alignment,
     out-of-scope recommendations) and returns a structured verdict.
  3. Hypothesis layer — findings-consistent external explanations, always
     confined to a clearly-labeled "Hypotheses (to verify)" section and
     never mixed with established facts.

Everything is generic: the playbook is data, not code, and matching is by
signal predicates evaluated against the findings dict.
"""
import json
import re


# ============================================================= PLAYBOOK
# Akamai-lever remediation playbook (draft). Each entry:
#   id, when: list of signal predicates (ALL must hold), levers, action (LLM
#   rewrites into customer prose), scope_tag (used by the scope guard).
# Signals are simple dotted-path + operator checks against findings.
AKAMAI_PLAYBOOK = [
    {
        # v6.9.9: FIRST when an unbaselined segment (e.g. a datacenter/cloud ISP,
        # bot, or ad-verification burst) dominates the affected page type. Its
        # heavy, unreweightable load can masquerade as a page slowdown, so the
        # source must be qualified before any performance work is warranted.
        "id": "verify_traffic_source",
        "when": ["traffic_source_suspect == true"],
        "levers": ["mPulse segmentation (bot / synthetic / ISP filters)",
                   "campaign & synthetic-monitoring configuration review"],
        "action": ("First determine whether the surging new traffic segment on the affected "
                   "page type is real users or synthetic/bot/ad-verification traffic (filter "
                   "bots and re-check the metric, and confirm the campaign or monitoring "
                   "configuration) before any performance optimisation."),
        "scope_tag": "traffic_source",
    },
    {
        "id": "ivm_hero_cold_cache",
        "applies_to": ["lcp", "fcp"],          # visual paint metrics with a hero element
        "when": ["verdict in traffic_mix_shift,mix_shift_with_local_regression,"
                 "multi_segment_mix_shift,multi_segment_regression",
                 "behavior.new_visitor_influx == true",
                 "traffic_source_suspect == false"],
        "levers": ["Image & Video Manager (adaptive/right-sized hero media)",
                   "EdgeWorkers (LCP element preload hint injection)"],
        "action": ("Right-size and preload the growing section's LCP element "
                   "(hero image/video) for cold-cache first-time visitors, and "
                   "serve adaptive quality on cellular connections."),
        "scope_tag": "edge_media",
    },
    {
        "id": "prefetch_event_landing",
        "applies_to": ["lcp", "fcp", "ttfb"],  # paint + server-wait
        "when": ["behavior.new_visitor_influx == true",
                 "behavior.anomaly.landing_share_pct > 70",
                 "traffic_source_suspect == false"],
        "levers": ["EdgeWorkers (Early Hints)",
                   "Adaptive Acceleration (automatic push/preload)"],
        "action": ("Enable early-hints/preload for the critical render-path "
                   "resources on the campaign landing pages so first paint is "
                   "not blocked for direct-entry visitors."),
        "scope_tag": "edge_hints",
    },
    {
        "id": "offload_regional_origin",
        "applies_to": ["lcp", "fcp", "ttfb"],
        "when": ["delivery.verdict == clean",
                 "within_regression.within_regression == true",
                 "traffic_source_suspect == false"],
        "levers": ["Tiered Distribution / cache key review",
                   "Cloud Wrapper (origin offload for cold regions)"],
        "action": ("Confirm the growing region is served from a nearby edge "
                   "tier and review the cache key so first-time visitors in "
                   "that region still benefit from a warm shared cache."),
        "scope_tag": "edge_cache",
    },
    {
        "id": "delivery_investigate",
        "applies_to": ["lcp", "fcp", "ttfb"],   # v6.9.11: NOT tbt (main-thread, delivery-irrelevant)
        "when": ["delivery.verdict == degraded"],
        "levers": ["mPulse + DataStream 2 correlation",
                   "Origin health / offload review"],
        "action": ("Investigate the delivery-path regression: correlate the "
                   "affected window in DataStream 2 with origin response times "
                   "and cache offload before any content change."),
        "scope_tag": "delivery_ops",
    },
    {
        "id": "third_party_release_audit",
        # v6.9.13: NOT ttfb. TTFB (Waiting Time) is a pre-render delivery metric
        # (delivery_first, resource_focus=[]), so third-party tags / resource
        # waterfall / front-end release — all POST-first-byte — cannot move it;
        # its within-regressions are covered by delivery_investigate instead.
        "applies_to": ["lcp", "fcp", "tbt"],
        "when": ["within_regression.within_regression == true",
                 "traffic_source_suspect == false"],
        "levers": ["Script Management / third-party tag review",
                   "release-change correlation"],
        "action": ("Verify no recent release or third-party tag change landed "
                   "on the affected page type in the anomaly window; compare the "
                   "resource waterfall between the two windows."),
        "scope_tag": "app_change",
    },
    {
        "id": "reduce_main_thread_blocking",
        "applies_to": ["tbt"],
        "when": ["verdict in traffic_mix_shift,mix_shift_with_local_regression,"
                 "multi_segment_mix_shift,multi_segment_regression,segment_regression",
                 "traffic_source_suspect == false"],
        "levers": ["Script Management (defer/async non-critical JS)",
                   "EdgeWorkers (offload work from the client)",
                   "third-party tag audit (long tasks)"],
        "action": ("Reduce main-thread blocking on the affected page type: defer or "
                   "split long-running scripts, remove or delay non-critical "
                   "third-party tags, and break up long tasks so the page stays "
                   "responsive."),
        "scope_tag": "app_change",
    },
]

VALID_SCOPE_TAGS = {p["scope_tag"] for p in AKAMAI_PLAYBOOK}


def _get_path(d, path):
    cur = d
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _eval_predicate(findings, pred):
    """Evaluate one predicate string against findings. Supports:
       'a.b == x', 'a.b > n', 'a.b < n', 'a.b in x,y,z'."""
    m = re.match(r"^(.+?)\s+(==|>|<|in)\s+(.+)$", pred.strip())
    if not m:
        return False
    path, op, rhs = m.group(1), m.group(2), m.group(3).strip()
    val = _get_path(findings, path.strip())
    if op == "in":
        opts = [x.strip() for x in rhs.split(",")]
        return str(val) in opts
    if op == "==":
        if rhs in ("true", "false"):
            return bool(val) == (rhs == "true")
        return str(val) == rhs
    try:
        num = float(rhs); val = float(val)
    except (TypeError, ValueError):
        return False
    return val > num if op == ">" else val < num


def match_playbook(findings, playbook=AKAMAI_PLAYBOOK, metric_key=None):
    """Return remediation entries whose predicates hold AND that apply to the
    active metric. metric_key comes from the metric profile (lcp/fcp/tbt/ttfb);
    when None, applicability is not filtered (back-compat)."""
    ctx = dict(findings)
    ctx["verdict"] = findings.get("verdict", {}).get("code")
    selected = []
    for entry in playbook:
        applies = entry.get("applies_to")
        if metric_key and applies and metric_key not in applies:
            continue                      # lever does not suit this metric
        if all(_eval_predicate(ctx, p) for p in entry["when"]):
            selected.append({"id": entry["id"], "levers": entry["levers"],
                             "action": entry["action"],
                             "scope_tag": entry["scope_tag"]})
    return selected


def route_actions_by_cause(findings, actions):
    """v6.9.17 (Gap 2): route remediation by the identified component cause so an
    action can never be sent to the wrong layer by a coarse flag.

    * cause=frontend/backend -> drop delivery (delivery_ops) actions, add the
      layer-appropriate investigation.
    * edge/offload (edge_cache) actions fire ONLY for a delivery/broad cause AND
      when a real GROWING region exists (from new_segment_probe, not a 1pp nudge),
      and are rewritten to NAME the actual region(s); otherwise dropped. This kills
      the old 'confirm the growing region' misfire when no region grew.
    The offload (edge_cache) gating applies even when component data is absent
    (cause is None) — growing_regions comes from new_segment_probe, which needs no
    component columns — so the 'growing region' misfire is fixed on older data too;
    the frontend/backend routing only adds/removes layer actions when a cause is
    identified."""
    # v6.9.34 (#10a): when the resolved cause is an unbaselined influx, the ONLY
    # appropriate remediation is to verify/exclude the traffic source — NOT a
    # front-end or delivery investigation (which route_actions_by_cause would
    # otherwise bolt on from the paint component cause, recreating the contradiction
    # primary_cause is meant to prevent). Return the single influx action.
    if ((findings.get("primary_cause") or {}).get("layer")) == "influx":
        _ix = findings.get("influx") or {}
        _dw = {"isp": "network", "country": "region"}.get(_ix.get("dim"), _ix.get("dim") or "segment")
        _top = ", ".join((_ix.get("unbaselined_top") or [])[:2]) or "new segments"
        # v6.9.35 (#10b): when the surge is on known hosting/datacenter networks, name
        # them and lead with the non-human hypothesis (user decision A).
        _dc = _ix.get("datacenter") or {}
        if _dc.get("is_datacenter"):
            _mn = ", ".join(_dc.get("matched_networks") or []) or _top
            _action = (f"Most of this change is a surge of traffic from known hosting / datacenter "
                       f"networks ({_mn}), which strongly suggests non-human traffic (bots, scrapers, "
                       f"synthetic monitoring, or paid-ad clicks) rather than a site slowdown. Verify "
                       f"the source, then exclude these networks from the metric and alert (a datacenter "
                       f"network can still carry legitimate corporate/VPN users, so confirm before "
                       f"filtering). Do not treat the composition shift as a front-end or delivery "
                       f"regression.")
        else:
            _action = (f"Most of this change is a surge of new, low-baseline {_dw} traffic (led by "
                       f"{_top}), not a site slowdown. Verify the source first: a large low-baseline "
                       f"influx from hosting / datacenter networks is often non-human (bots, scrapers, "
                       f"synthetic monitoring, or paid-ad clicks). If non-human, exclude those networks "
                       f"from the metric and alerting; if it is a genuine audience event (campaign or "
                       f"launch), re-baseline against it rather than reading the composition shift as a "
                       f"front-end or delivery regression.")
        return [{
            "id": "verify_influx_source",
            "levers": ["traffic-source / ASN audit", "bot & synthetic-monitor filtering",
                       "metric & alert exclusion of datacenter networks"],
            "action": _action,
            "scope_tag": "traffic_source"}]
    ca = findings.get("component_attribution") or {}
    cause = ca.get("cause")
    growing = findings.get("growing_regions") or []
    ssr = findings.get("segment_self_regressions") or []
    if ssr:
        _t = ssr[0]
        _lab, _dw = segment_label_and_word(_t)
        scope = f"the {_lab} {_dw}"
    else:
        scope = "the affected segment"
    nondelivery = cause in ("frontend", "nav_overhead", "backend")   # first-byte is NOT the driver
    out = []
    for a in actions:
        st = a.get("scope_tag")
        if st == "edge_cache":
            if growing and not nondelivery:
                names = ", ".join(humanize_region(g["segment"]) for g in growing[:3])
                out.append(dict(a, action=(
                    f"A growing region ({names}) may be hitting a cold origin: confirm it is served from "
                    f"a nearby edge tier and review the cache key so its first-time visitors benefit from a "
                    f"warm shared cache.")))
            continue  # otherwise drop the offload action (no growing region, or wrong layer)
        if st == "delivery_ops" and nondelivery:
            continue  # delivery investigation is irrelevant for a front-end/backend cause
        out.append(a)
    if cause == "frontend":
        out.append({
            "id": "frontend_investigation",
            "levers": ["Script Management (defer/async, third-party tag audit)",
                       "EdgeWorkers (offload main-thread work)",
                       "front-end release / deploy correlation"],
            "action": (f"Front-end rendering is the dominant layer for {scope} — more than delivery "
                       f"(waiting) or pre-request overhead — so start on the front end. Compare the "
                       f"resource waterfall and render-blocking resources between the two windows scoped to "
                       f"{scope}, and check for a recent front-end release or third-party tag change "
                       f"targeting it."),
            "scope_tag": "app_change"})
    elif cause in ("nav_overhead", "backend"):
        # v6.9.23: backend-waiting is PRE-REQUEST overhead (redirects, DNS/TLS/connection,
        # service worker, Critical-CH restart, UNO), NOT server processing (that lives in
        # waiting/first-byte). Route on UNO: if UNO dominates it is audience/navigation;
        # otherwise it is the pre-request network/browser steps, not the origin app.
        _uno = (ca.get("uno") or {}).get("delta")
        if _uno is not None and _uno >= 50:
            out.append({
                "id": "backend_audience_audit",
                "levers": ["referrer / landing-source review", "device-tier segmentation"],
                "action": (f"Pre-request overhead rose for {scope} with elevated unattributed nav overhead "
                           f"(UNO) while waiting (delivery) was flat — check for an influx of lower-end "
                           f"devices, external or missing referrers, or more landing entries; this points at "
                           f"audience/navigation factors rather than the site's own front-end code."),
                "scope_tag": "app_change"})
        else:
            out.append({
                "id": "pre_request_investigation",
                "levers": ["redirect / DNS / TLS / connection review", "service worker & Critical-CH audit"],
                "action": (f"Pre-request overhead rose for {scope} while waiting (delivery) was flat — the "
                           f"extra time is before the request goes out, so review redirects, DNS/TLS/connection "
                           f"setup, service-worker startup, and any client-hints (Critical-CH) reconnection for "
                           f"that segment rather than the origin response or front-end."),
                "scope_tag": "app_change"})
    return out


def local_regression_actions(findings):
    """v6.9.6: when the overall metric did NOT degrade (improved / no_action), the
    degradation playbook must not fire (no delivery/CDN investigation for a metric
    that got better). The only thing worth acting on is a page type that regressed
    ON ITS OWN under the overall improvement — build those as the recommendations."""
    acts = []
    for r in (findings.get("segments", {}).get("focus_list") or []):
        if not r.get("genuine_regression"):
            continue
        rp = r.get("resource_probe") or {}
        if rp.get("heavier"):
            detail = resource_change_phrase(rp, rp.get("exceeded") or [])
            cause = (f"its page weight also rose ({detail}), so check for a content or "
                     f"third-party change")
        else:
            _fell, _n, _a = _reqcount_fell(rp)
            if _fell:
                cause = (f"its request count actually fell (from {fmt_num(_n)} to {fmt_num(_a)}), so the "
                         f"cause is execution-side (main-thread work or third-party scripts)")
            else:
                cause = ("its page weight was unchanged, so the cause is execution-side "
                         "(main-thread work or third-party scripts)")
        acts.append({
            "id": f"local_regression_{r['segment']}",
            "levers": ["Script Management / third-party tag review", "release-change correlation"],
            "action": (f"Investigate the '{r['segment']}' page type's own regression: its p75 rose "
                       f"even though the overall metric improved, and {cause}. Compare the resource "
                       f"waterfall and recent releases for that page type."),
            "scope_tag": "app_change",
        })
    return acts


# ============================================================= HYPOTHESES
# ISO-ish region codes seen in beacon data -> customer-readable names. Unknown
# codes fall through unchanged, so this never blocks a new market appearing.
REGION_NAMES = {
    "in": "India", "tr": "Turkey", "za": "South Africa", "sec": "Korea",
    "th": "Thailand", "jp": "Japan", "us": "the United States",
    "uk": "the United Kingdom", "de": "Germany", "fr": "France",
    "br": "Brazil", "mx": "Mexico", "latin": "Latin America",
    "ph": "the Philippines", "vn": "Vietnam", "id": "Indonesia",
    "my": "Malaysia", "sg": "Singapore", "ae": "the UAE", "sa": "Saudi Arabia",
    "eg": "Egypt", "pl": "Poland", "it": "Italy", "es": "Spain",
    "nl": "the Netherlands", "au": "Australia", "ca": "Canada",
    "cn": "China", "hk": "Hong Kong", "tw": "Taiwan", "ru": "Russia",
    "levant": "the Levant", "africa_en": "English-speaking Africa",
}

def humanize_region(code):
    c = str(code).strip().lower()
    return REGION_NAMES.get(c, str(code))


def _visible_segments(findings):
    """Segment values actually NAMED in the 'What Changed' body — across every
    dimension (page type, country, ISP, device, network). v6.9.12 (Fix #2): a
    hypothesis may only name a specific value if the reader can see it here, so
    it never asserts, say, a country pulled from the loose focus drilldown that
    the strict focus_breakdown gate (grew AND slower AND material) filtered out.
    Generalised beyond country: any future drilldown-sourced naming uses the
    same gate, so the inconsistency cannot recur on another field."""
    vis = set()
    for b in (findings.get("focus_breakdown") or []):
        vis.add(str(b.get("segment")))
    for s in (findings.get("new_segments") or []):
        vis.add(str(s.get("segment")))
    return vis


def derive_hypotheses(findings):
    """Findings-consistent external explanations. Deterministic seeds the LLM
    may phrase; each is explicitly a hypothesis, never asserted as fact."""
    hyps = []
    # v6.9.34 (#10a): when the change is an unbaselined influx, LEAD with the
    # verify-the-source / possibly-non-human hypothesis so it frames the rest.
    _ix = findings.get("influx") or {}
    if _ix.get("gate") in ("reclassify", "caveat"):
        _dw = {"isp": "network", "country": "region"}.get(_ix.get("dim"), _ix.get("dim") or "segment")
        _top = ", ".join((_ix.get("unbaselined_top") or [])[:2]) or "new segments"
        # v6.9.35 (#10b): when the surging networks are known hosting/datacenter
        # providers, state the non-human hypothesis MORE strongly and name them +
        # the corroborating signature (user decision A: strong hypothesis, not fact;
        # number-free so it stays self-check clean).
        _dc = _ix.get("datacenter") or {}
        if _dc.get("is_datacenter"):
            _mn = ", ".join(_dc.get("matched_networks") or []) or _top
            _sg = _dc.get("signals") or {}
            _bits = []
            if (_sg.get("near_zero_rtt_pct") or 0) >= 40:
                _bits.append("near-zero round-trip times")
            if (_sg.get("corporate_conn_pct") or 0) >= 40:
                _bits.append("Corporate connection type")
            if (_sg.get("linux_desktop_pct") or 0) >= 30:
                _bits.append("Linux desktop sessions")
            if (_sg.get("paidmedia_pct") or 0) >= 40:
                _bits.append("paid-media tagging")
            _sigc = (" The surge is concentrated in " + ", ".join(_bits) +
                     ", a signature typical of automated clients.") if _bits else ""
            hyps.append(
                f"The surging {_dw}s ({_mn}) are known hosting / datacenter providers, which "
                f"strongly suggests this influx is non-human traffic (bots, scrapers, synthetic "
                f"monitoring, or paid-ad clicks) rather than real visitors.{_sigc} Verify the "
                f"source and consider excluding these networks from the metric and alert; note a "
                f"datacenter network can still carry legitimate corporate or VPN users, so confirm "
                f"before filtering.")
        else:
            hyps.append(
                f"A surge of new, low-baseline {_dw} traffic (led by {_top}) entered the anomaly "
                f"window; influxes from hosting / datacenter networks are frequently non-human (bots, "
                f"scrapers, synthetic monitoring, or paid-ad clicks) rather than a real audience — "
                f"verify the source before treating the change as a site regression.")
    beh = findings.get("behavior", {})
    if beh.get("new_visitor_influx"):
        where = ""
        # v6.9.12 (Fix #2): only name a country the body actually shows.
        vis = _visible_segments(findings)
        dd = findings.get("segments", {}).get("drilldown", {}).get("country") or []
        gainers = [r for r in dd if r.get("share_delta_pp", 0) > 1 and str(r["segment"]) in vis]
        if gainers:
            names = [humanize_region(r["segment"]) for r in gainers[:2]]
            where = " concentrated in " + " and ".join(names)
        # v6.9.29 (#4): the "empty browser caches -> slower first loads" mechanism only
        # applies to paint/load metrics (FCP/LCP), where client-side resource loading
        # drives the metric. For TTFB (server first byte) and TBT (main-thread) a
        # first-time visitor's cold browser cache is not the mechanism, so state the
        # influx as something to verify without the unsupported cache-causal claim.
        _pk = (findings.get("meta") or {}).get("profile")
        if _pk in ("lcp", "fcp"):
            hyps.append("A marketing campaign or product-announcement event drove "
                        "a burst of first-time visitors" + where + ", which arrive "
                        "with empty browser caches and therefore slower first loads.")
        else:
            hyps.append("A marketing campaign or product-announcement event may have driven "
                        "a burst of first-time visitors" + where + "; verify whether this influx "
                        "coincides with the change — it is an audience shift, not by itself a "
                        "cause of this metric.")
    # v6.9.34 (#10a): on an influx reclassify, suppress the "a release/third-party
    # change slowed the section" and the broad-slowdown hypotheses below — both read
    # the page/device within-effect, which is exactly the influx artifact; emitting
    # them would contradict the composition-shift verdict (the TBT mis-report showed
    # the broad-spread branch asserting a "front-end broad slowdown" under influx).
    _influx_reclass = (_ix.get("gate") == "reclassify")
    if not _influx_reclass and findings.get("within_regression", {}).get("within_regression"):
        hyps.append("A content or third-party change may have shipped to the "
                    "affected section shortly before the window, adding to its "
                    "load time independently of the traffic shift.")
    cov = findings.get("coverage")
    if cov and not cov.get("sufficient") and not _influx_reclass:
        # v6.9.14 (P2): "broadly distributed" is a LOCATION fact (coverage). The
        # MECHANISM (composition shift vs genuine slowdown) must be read from the
        # decomposition, not assumed — otherwise this hypothesis can claim a
        # "composition shift" while the mix/within split says the change is mostly
        # a genuine within-regression. Describe the spread; read the cause.
        _dec = findings.get("decomposition") or {}
        _mix = abs(_dec.get("mix_effect_ms", 0) or 0)
        _win = abs(_dec.get("within_effect_ms", 0) or 0)
        _tot = _mix + _win
        _wf = (_win / _tot) if _tot > 1e-9 else None
        # v6.9.29 (#4): the broad-spread "likely driver" must be consistent with the
        # metric type AND the observed layer attribution — never name a layer the
        # evidence shows did not move. delivery/origin is a candidate only for a
        # delivery-relevant metric whose delivery layer actually rose (or whose
        # component cause IS delivery); for a main-thread metric (TBT) or when the
        # rise sits in the front end / pre-request overhead, delivery/origin is
        # excluded. This previously suggested "a delivery/origin regression" even
        # when the same report showed first-byte held — contradicting its own evidence.
        _comp_cause = (findings.get("component_attribution") or {}).get("cause")
        _deliv_rel = bool(findings.get("delivery_relevant", True))
        _deliv_degraded = ((findings.get("delivery") or {}).get("verdict") == "degraded")
        _verify = "release and origin timing" if _deliv_rel else "release timing"
        if _wf is not None and _wf >= 0.60:
            if not _deliv_rel:
                _driver = ("a front-end / main-thread change (JavaScript, long tasks, or third-party "
                           "scripts) or a release touching many page types; verify against release timing")
            elif _comp_cause == "frontend":
                _driver = ("a front-end change (a release or third-party script) across many page "
                           "types; verify against release timing")
            elif _comp_cause == "nav_overhead":
                _driver = ("rising pre-request overhead (DNS/TLS/connection, service worker, or "
                           "unattributed nav overhead) across many page types; verify connection "
                           "setup and routing")
            elif _comp_cause == "delivery" or _deliv_degraded:
                _driver = ("a delivery/origin regression or a release touching many page types; "
                           "verify against release and origin timing")
            else:
                _driver = ("a release or platform change touching many page types; verify against "
                           "release timing")
            _cause = ("the decomposition attributes it mostly to segments genuinely "
                      "slowing (not composition), so the likely driver is a broad "
                      "slowdown across many pages — " + _driver + ".")
        elif _wf is not None and _wf <= 0.40:
            _cause = ("a wide composition shift (or a release touching many page types) "
                      "is the likely driver; verify against release timing.")
        else:
            _cause = ("both a composition shift and genuine slowdown contribute across "
                      "many pages; verify against " + _verify + ".")
        hyps.append("Most of the change is broadly distributed rather than "
                    "localised to the named page types — " + _cause)
    return hyps


# ============================================================= CRITIC
def build_critic_prompt(report_text, findings_text):
    return f"""You are a strict reviewer auditing a performance report draft
against its source findings. Return ONLY a JSON object, no prose.

Check for these problems:
- "invented_numbers": any number in the report not present in FINDINGS.
- "symptom_as_cause": any associated symptom (e.g. cache hit rate, bytes,
  session-entry share) described as a driver/cause/root cause.
- "verdict_conflict": any statement contradicting findings.verdict.sentence.
- "unsupported_causal_claim": a causal claim not backed by findings.
- "missing_focus_section": a page type in findings.segments.focus_list not
  mentioned in the report.
- "missing_required_section": the report omits any of these headings —
  Executive Summary, What Changed, What Did Not Change, Recommended Actions,
  Monitoring Notes (and Hypotheses when findings.hypotheses is non-empty).
- "invented_section": a heading that is not part of that required set, such as
  a heading copied from a findings key rather than the report spec.
- "missing_recommendations": findings.remediation_playbook is non-empty but the
  report contains no corresponding actions.

Return exactly:
{{"pass": true|false,
  "issues": [{{"type": "<one of the above>", "detail": "<short quote or note>"}}],
  "severity": "none|minor|major"}}

FINDINGS:
{findings_text}

REPORT DRAFT:
{report_text}
"""


def parse_critic_response(text):
    """Robustly extract the critic JSON."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"pass": True, "issues": [], "severity": "none",
                "_parse_error": True}
    try:
        obj = json.loads(m.group(0))
        obj.setdefault("pass", not obj.get("issues"))
        obj.setdefault("issues", [])
        obj.setdefault("severity", "none")
        return obj
    except json.JSONDecodeError:
        return {"pass": True, "issues": [], "severity": "none",
                "_parse_error": True}


# ============================================================= SCOPE GUARD
def check_recommendation_scope(report_text, allowed_playbook_actions):
    """Deterministic guard: the Recommended Actions section should not stray
    into levers outside the matched playbook. We check that the section does
    not introduce recommendation verbs about systems we never selected.
    Returns a list of out-of-scope hints (advisory)."""
    # extract the actions section
    m = re.search(r"##\s*Recommended Actions(.*?)(?:\n##|\Z)", report_text,
                  re.DOTALL | re.IGNORECASE)
    if not m:
        return []
    section = m.group(1).lower()
    # systems that must only appear if a matching playbook entry was selected
    guarded = {
        "waf": "security", "rate limit": "security", "captcha": "security",
        "database": "backend", "sql": "backend",
        "autoscal": "backend", "kubernetes": "backend",
    }
    offenders = []
    for term, area in guarded.items():
        if term in section:
            offenders.append(f"out-of-scope ({area}): '{term}'")
    return offenders


# ============= v6.9.32: cross-section cause-consistency gate =============
_DELIVERY_FIRST_PHRASES = (
    "cdn or origin behavior should be investigated first",
    "investigate the delivery-path regression",
    "delivery layer (cdn/origin) slowed broadly",
    "this regression sits in the delivery layer",
    "degraded delivery signals",
)
_NONDELIVERY_PHRASES = (
    "this is a front-end issue, not delivery",
    "not delivery (cdn/origin)",
    "delivery is not a driver",
    "front-end rendering is the dominant layer",
    "investigate the front end first",
)


def check_cause_consistency(report_text, findings):
    """v6.9.32: advisory cross-section check — do all sections agree on WHETHER the
    driver is the delivery layer? Returns human-readable conflict notes (empty =
    consistent). It NEVER aborts delivery (v6.9.25): a report is always shipped;
    this only logs, so a future unconverted consumer is caught at generation time
    rather than in a customer's inbox.

    The single source of truth is findings.primary_cause (resolve_primary_cause). A
    conflict is: the report asserts 'investigate delivery first / delivery slowed
    broadly' while primary_cause is NOT delivery, or asserts 'this is not delivery /
    delivery is not a driver' while primary_cause IS delivery."""
    pc = findings.get("primary_cause") or {}
    is_delivery = bool(pc.get("is_delivery"))
    low = report_text.lower()
    issues = []
    if is_delivery:
        for p in _NONDELIVERY_PHRASES:
            if p in low:
                issues.append(f"non-delivery claim '{p}' under a delivery primary cause")
    else:
        for p in _DELIVERY_FIRST_PHRASES:
            if p in low:
                issues.append(f"delivery-first claim '{p}' under non-delivery primary "
                              f"cause (layer={pc.get('layer')})")
    return sorted(set(issues))



# ========================================================================
# Cell 4c — v5 fallback extension: playbook-grounded actions + hypotheses in the deterministic report
def render_fallback_report_v5(f):
    base = render_fallback_report(f)  # emits tokens; resolved by caller
    # replace the generic Recommended Actions block with playbook actions when present
    pb = f.get("remediation_playbook") or []
    if pb:
        lines = base.split("\n")
        out, i = [], 0
        while i < len(lines):
            if lines[i].strip().lower().startswith("## recommended actions"):
                out.append("## Recommended Actions")
                for e in pb:
                    levers = "; ".join(e["levers"])
                    out.append(f"- {e['action']} (Akamai: {levers})")
                # skip original action bullets until next section
                i += 1
                while i < len(lines) and not lines[i].startswith("## "):
                    i += 1
                continue
            out.append(lines[i]); i += 1
        base = "\n".join(out)
    # append hypotheses section
    hyps = f.get("hypotheses") or []
    if hyps:
        base += "\n\n## Hypotheses (to verify)\n" + "\n".join(f"- {h}" for h in hyps)
    return base



# ========================================================================  (from Cell 12: LLM prompt builder)
def build_llm_prompt_v63(findings_text, section_facts, want_hypotheses):
    """v6.3: the pre-written-facts guidance sits in the MIDDLE and the section
    spec goes LAST. In v6.2 the facts instruction was the final thing the model
    read, and a 7B model let it override the structure spec — it emitted the
    fact keys as headings and dropped four required sections."""
    base = build_llm_prompt(findings_text)
    base = base.replace(
        "## Recommended Actions\n(3-4 practical actions matched to the verdict code.)",
        "## Recommended Actions\n(Use ONLY the actions in findings.remediation_playbook. "
        "Phrase each as a concrete step and name its Akamai lever(s). Do NOT invent "
        "actions or mention systems not in the playbook.)")

    facts_block = ["", "PRE-WRITTEN SENTENCES — already grouped by the section that should",
                   "contain them. Use each sentence inside its listed section, verbatim or",
                   "with minimal rewording. These labels are NOT headings: never create a",
                   "section named after them, and never output the JSON keys themselves.",
                   "Do not re-derive figures from elsewhere in the JSON."]
    for sec, sentences in section_facts.items():
        facts_block.append(f"  [use inside '## {sec}']")
        for s_ in sentences:
            facts_block.append(f"    - {s_}")
    base += "\n" + "\n".join(facts_block)

    required = list(REQUIRED_SECTIONS)
    if want_hypotheses:
        required.insert(4, "Hypotheses (to verify)")
    base += ("\n\nOUTPUT CONTRACT (this overrides anything above if they conflict):\n"
             "Return plain Markdown with EXACTLY these '##' headings, in this order, and no "
             "others:\n" + "\n".join(f"  ## {s_}" for s_ in required) + "\n"
             "Every one of these sections must be present and non-empty. Do not add extra "
             "sections. No code fences, no reasoning traces.")
    return base



def run_v6(csv_path, *, sec_dir, processed_dir=None, metadata_path=None,
           timer_metric=None, subject_prefix=""):
    """Run the v6 pipeline on one CSV and return report artifacts.

    Returns a dict: report_md, report_source, email_subject, email_plain,
    email_html, severity, verdict_code, findings, metric_name.
    """
    global _CLIENT
    sec_dir = Path(sec_dir)
    _CLIENT = GatewayClient(GatewayConfig.load(sec_dir / "inference-gateway"))
    LLM_MODEL = _CLIENT.cfg.model
    if processed_dir is not None:
        processed_dir = Path(processed_dir)
    if metadata_path is None and processed_dir is not None:
        metadata_path = processed_dir / (Path(csv_path).stem + ".meta.json")


    import re
    # Cell 5 — Data load + sample-integrity gate
    import json, warnings
    import pandas as pd
    warnings.filterwarnings("ignore")

    csv_path = Path(csv_path)
    # Derive the metric (timer) name from the filename, e.g.
    #   sample_data_7-23_1118_firstcontentfulpaint_iter5_win1_inter5.csv -> firstcontentfulpaint
    # Falls back to the TIMER_METRIC env override, then to a safe default.
    _KNOWN_TIMERS = ["largestcontentfulpaint", "firstcontentfulpaint",
                     "firstinputdelay", "cumulativelayoutshift", "timetofirstbyte",
                     "interactiontonextpaint", "firstpaint", "domcontentloaded",
                     "pageloadtime", "loadeventend"]
    def _derive_metric_name(filename):
        stem = Path(filename).stem.lower()
        for t in _KNOWN_TIMERS:                       # exact known metric wins
            if t in stem:
                return t
        # otherwise take the token between the timestamp and the run params
        m = re.search(r"_(\d{3,4})_([a-z][a-z0-9]+?)_(?:iter|win|inter)", stem)
        if m:
            return m.group(2)
        return os.getenv("TIMER_METRIC", "timer")

    METRIC_NAME = timer_metric or _derive_metric_name(csv_path.name)
    METRIC_PROFILE = resolve_metric_profile(METRIC_NAME)
    # per-metric constants override the LCP-era defaults from Cell 1
    ARTIFACT_MS       = int(os.getenv("ARTIFACT_MS", METRIC_PROFILE["artifact_ms"]))
    SEVERITY_FLOOR_MS = int(os.getenv("SEVERITY_FLOOR_MS", METRIC_PROFILE["severity_floor_ms"]))
    EFFECT_FLOOR_MS   = int(os.getenv("EFFECT_FLOOR_MS", METRIC_PROFILE["effect_floor_ms"]))
    print(f"metric: {METRIC_NAME} -> profile '{METRIC_PROFILE['profile_key']}' "
          f"({METRIC_PROFILE['abbrev']}); good<{METRIC_PROFILE['good_ms']} "
          f"poor>{METRIC_PROFILE['poor_ms']} artifact>{ARTIFACT_MS} "
          f"severity_floor={SEVERITY_FLOOR_MS}ms hero_element={METRIC_PROFILE['hero_element']}")

    df = pd.read_csv(csv_path)
    print(f"loaded {len(df):,} rows from {csv_path}")

    # ---- ground truth: prefer upstream sidecar metadata over the (possibly sampled) CSV
    source_meta = None
    if metadata_path and Path(metadata_path).is_file():
        source_meta = json.loads(Path(metadata_path).read_text())
        print("sidecar metadata found — report numbers will use SOURCE stats")
        for lab, key in [(0, "normal"), (1, "anomaly")]:
            sp = float(df.loc[df[LABEL_COL]==lab, TIMER_COL].quantile(.75))
            gt = float(source_meta["windows"][key]["p75"])
            drift = abs(sp - gt) / gt * 100
            print(f"  {key}: sample p75={sp:.1f} vs source p75={gt:.1f} (drift {drift:.2f}%)")
            if drift > SAMPLE_DRIFT_TOL:
                raise RuntimeError(
                    f"Sample does not represent source data for '{key}' window "
                    f"({drift:.1f}% p75 drift > {SAMPLE_DRIFT_TOL}%). "
                    "Fix upstream sampling (use stratified label x timer-decile sampling) before reporting.")
    else:
        print("[warn] no sidecar metadata — falling back to CSV-computed stats. "
              "Upstream should emit window counts + percentiles at export time.")

    # ---- derived, dataset-agnostic features
    df["page_group"] = derive_page_group(df["url"]) if "url" in df else "all"
    df["referrer_present"] = df["referrer"].notna() if "referrer" in df else False
    df["mem_bucket"] = df["deviceMemory"].map(mem_bucket) if "deviceMemory" in df else "na"
    df["rtt_bucket"] = df["rtt"].map(rtt_bucket) if "rtt" in df else "na"
    # v6.9.37 (#10c): datacenter-vs-other ISP bucket for the mix/within decomposition
    # basis (raw isp has ~thousands of values -> too sparse for a DFL cell key).
    df["isp_bucket"] = isp_dc_bucket(df["isp"]) if "isp" in df else "na"

    # ---- representative URL per page group, so the report can cite a concrete
    #      example page instead of only an abstract group name.
    def representative_urls(frame, group_col="page_group", url_col="url",
                            skip=("other", "unknown", "all")):
        """Most frequent concrete URL (query string stripped) per page group."""
        mapping = {}
        if url_col not in frame:
            return mapping
        for grp, sub in frame.groupby(group_col):
            if str(grp) in skip:
                continue
            urls = sub[url_col].dropna().astype(str).map(lambda u: u.split("?")[0])
            if urls.empty:
                continue
            mapping[str(grp)] = urls.value_counts().index[0]
        return mapping

    PAGE_GROUP_URLS = representative_urls(df)
    print(f"representative URLs mapped for {len(PAGE_GROUP_URLS)} page groups")


    # Cell 6 — Step A: window statistics + severity gate
    win = compute_window_stats(df, TIMER_COL, LABEL_COL)
    if source_meta:   # override headline percentiles with source ground truth
        for key in ("normal", "anomaly"):
            win[key].update({k: source_meta["windows"][key][k]
                             for k in ("count","mean","p50","p75","p90","p95","p99")
                             if k in source_meta["windows"][key]})
        win["delta_p75_ms"]  = round(win["anomaly"]["p75"] - win["normal"]["p75"], 2)
        win["delta_p75_pct"] = round(win["delta_p75_ms"] / win["normal"]["p75"] * 100, 2)

    severity, severity_msg = classify_severity(win, abs_floor_ms=SEVERITY_FLOOR_MS)
    print(f"p75: {win['normal']['p75']} -> {win['anomaly']['p75']} "
          f"({win['delta_p75_ms']:+}ms, {win['delta_p75_pct']:+}%)  "
          f"CI95={win['delta_p75_ci95']}  MW-p={win['mannwhitney_p']:.2e}")
    print(f"severity: {severity} — {severity_msg}")


    # Cell 7 — Step B: artifact/outlier audit
    outliers = audit_outliers(df, TIMER_COL, LABEL_COL, ARTIFACT_MS)
    for k, v in outliers["windows"].items():
        print(f"{k:>7}: {v['artifact_count']} beacons >{ARTIFACT_MS/1000:.0f}s "
              f"({v['artifact_share_pct']}%), mean inflated by {v['mean_inflation_ms']}ms, "
              f"max={v['max_timer_ms']:,}ms")


    # Cell 8 — Step C: decomposition, mover discovery, MULTI-focus selection (v4)
    decomp={}
    for d in [PRIMARY_DIM, *SECONDARY_DIMS[:2], [PRIMARY_DIM, SECONDARY_DIMS[0]]]:
        r=mix_within_decomposition(df, d, TIMER_COL, LABEL_COL)
        decomp[r["dim"]]=r
        print(f"[{r['dim']:<22}] Δmean={r['total_delta_ms']:+}ms = "
              f"mix {r['mix_effect_ms']:+} + within {r['within_effect_ms']:+}")

    # v6.8: decompose the SAME statistic the report leads with. Percentiles are not
    # additive, so this uses a reweighted counterfactual (DFL) rather than the
    # mean-based Oaxaca split, which quoted a different figure from the headline.
    # v6.9.2: decompose on an INTERACTED cell key (page_group x device-memory x
    # paid-media) so a composition shift toward heavier sub-segments (e.g. more
    # paid / low-memory traffic within a page group) is counted as MIX, not
    # misattributed to a genuine per-section slowdown (WITHIN).
    # v6.9.5: also control network environment (connection type, RTT) via a
    # common-support guard, so a shift toward slow-network users reads as MIX.
    _decomp_base = [PRIMARY_DIM] + [c for c in ("mem_bucket", "paidmedia") if c in df]
    p75_decomp = robust_decomp(df, _decomp_base, ENV_EXTRA_DIMS, q=0.75,
                               timer_col=TIMER_COL, label_col=LABEL_COL)
    # v6.9.39 (#10a follow-up): record which environment axes the common-support rule
    # DROPPED from the headline split, as machine-readable metadata only (no report-text
    # change — nothing renders this key). _key_used already lists the axes kept; naming the
    # dropped extras lets an analyst see why e.g. the network (isp) axis is absent from the
    # decomposition without recomputing it. On an unbaselined influx the dropped isp axis is
    # the whole story — that composition effect is quantified in findings["influx"] instead.
    _used = p75_decomp.get("_key_used") or []
    p75_decomp["dropped_extras"] = [d for d in ENV_EXTRA_DIMS if d not in _used]
    materiality = effect_materiality(p75_decomp, abs_floor_ms=EFFECT_FLOOR_MS)
    print(f"[p75 decomposition] Δ{p75_decomp['total_delta_ms']}ms = "
          f"mix {p75_decomp['mix_effect_ms']:+} + within {p75_decomp['within_effect_ms']:+} "
          f"(common support {p75_decomp['common_support_pct']}%) | "
          f"material: mix={materiality['mix_material']}, within={materiality['within_material']}")

    primary_movers=top_movers(df, PRIMARY_DIM, TIMER_COL, LABEL_COL, min_n=MIN_SEG_N)

    # v4: select ALL qualifying problem sections, ranked by contribution
    focus_selection=select_focus_segments(primary_movers, win, PRIMARY_DIM,
                                          min_share_pp=MIN_SHARE_PP, min_p75_delta=SEVERITY_FLOOR_MS,
                                          max_focus=MAX_FOCUS, contribution_floor=EFFECT_FLOOR_MS)
    focus_list=focus_selection["focus_list"]
    focus=focus_list[0] if focus_list else None          # primary, for localization/behavior drill
    focus_segments=[r["segment"] for r in focus_list]

    # coverage: do the identified page types explain the sitewide p75 shift?
    # v6.9.8: remove headline focus AND demoted additional_segments, so a mover
    # that was demoted (materiality gate) is not miscounted as unexplained.
    _cov_segments = focus_segments + [s for s in (focus_selection.get("additional_segments") or [])
                                      if s not in focus_segments]
    coverage=coverage_check(df, PRIMARY_DIM, _cov_segments, TIMER_COL, LABEL_COL) if focus_segments else None
    other_watch=other_bucket_watch(primary_movers)

    localization, drilldown = None, {}
    focus_composition = []
    focus_df=df
    if focus:
        localization=localization_check(df, PRIMARY_DIM, focus["segment"], TIMER_COL, LABEL_COL)
        focus_df=df[df[PRIMARY_DIM].astype(str)==focus["segment"]]
        for d in SECONDARY_DIMS:
            drilldown[d]=top_movers(focus_df, d, TIMER_COL, LABEL_COL, min_n=max(100, MIN_SEG_N//2))
        # v6.9.2: which audience/device sub-segments drove the focus section's rise
        # v6.9.10: min_n=100 (not MIN_SEG_N//2=150) so a sub-segment that was
        # small in the normal window but exploded in the anomaly window (e.g.
        # US inside tvs: 124 normal rows -> 4,349 anomaly rows) still qualifies.
        # top_movers requires min_n in BOTH windows, so a too-high floor hides
        # exactly the anomaly-driven influx we most want to name. 100 rows is
        # still enough for a rough p75; truly baseline-less segments (<100 normal)
        # are caught separately by new_segment_probe.
        focus_composition=focus_breakdown(
            focus_df, ["paidmedia", "mem_bucket", "country", "connectiontype",
                       "deviceType", "isp", "rtt_bucket"],
            float(focus["p75_normal"]), TIMER_COL, LABEL_COL, min_n=100)
        # v6.9.3: align the focus section's example URL with the growth story. If
        # the breakdown pins the growth to a country, cite a URL from THAT country
        # in the anomaly window rather than the overall most-frequent one (which
        # can be a different region than the one the report calls out).
        _top_country = next((b["segment"] for b in focus_composition if b["dim"] == "country"), None)
        if _top_country and "url" in focus_df and "country" in focus_df:
            _sub = focus_df[(focus_df[LABEL_COL] == 1)
                            & (focus_df["country"].astype(str) == _top_country)]
            _urls = _sub["url"].dropna().astype(str).map(lambda u: u.split("?")[0])
            if len(_urls):
                PAGE_GROUP_URLS[focus["segment"]] = _urls.value_counts().index[0]

    # v6.9.5: NEW / SURGING environment segments (e.g. a cloud-ISP burst) that the
    # DFL decomposition cannot reweight — surfaced by name so their impact is not
    # silently read as a per-page genuine slowdown. v6.9.9: computed BEFORE the
    # focus loop so each focus can test whether such a segment dominates its own
    # traffic (and therefore contaminates its apparent within-regression).
    new_segments = new_segment_probe(df, ["isp", "country", "connectiontype"], TIMER_COL, LABEL_COL)
    if new_segments:
        print("new/surging segments:", [(s["dim"], s["segment"],
              f"{s['normal_share_pct']}->{s['anomaly_share_pct']}%") for s in new_segments])

    # v6.9.16 (Gap 3): generic scan for a segment (region/ISP/device) that slowed
    # on its OWN — even with flat/falling traffic — which the traffic-growth
    # probes above miss. No value is hard-coded; every dim value is tested alike.
    # v6.9.33 (#9): scan the shared SECONDARY_DIMS (country, connectiontype,
    # deviceType, isp) instead of a hand-maintained subset. connectiontype was in
    # SECONDARY_DIMS and used by the decomposition / new-segment probes but was
    # dropped only here — an inconsistency, not a deliberate exclusion. browser/os
    # stay out by design (collinear with device; client-side, less delivery-actionable).
    segment_self_regressions = segment_self_regression_scan(
        df, SECONDARY_DIMS, TIMER_COL, LABEL_COL,
        min_n=MIN_SEG_N, floor_ms=SEVERITY_FLOOR_MS, excess_floor=EFFECT_FLOOR_MS)
    if segment_self_regressions:
        print("segment self-regressions:", [(s["dim"], s["segment"],
              f"{s['p75_normal']}->{s['p75_anomaly']}ms share {s['share_delta_pp']:+}pp") for s in segment_self_regressions[:5]])

    # v6.9.17 (Gap 2): for paint metrics, attribute the rise to delivery / backend /
    # frontend (=metric-backend). The `cause` is the single source of truth the
    # narrative and action routing read, so an action can no longer be sent to the
    # wrong layer by a coarse flag. Skipped for non-paint metrics / older data.
    component = None
    if METRIC_PROFILE["profile_key"] in ("lcp", "fcp"):
        # v6.9.23: judge layer materiality by EFFECT_FLOOR_MS (the same 'material effect'
        # bar the mix/within decomposition uses), so a real secondary layer (e.g. a
        # front-end +139 ms under a delivery-dominant FCP rise) is not dismissed as flat.
        component = component_attribution(df, TIMER_COL, LABEL_COL, floor_ms=EFFECT_FLOOR_MS)
        if component:
            print(f"component attribution: cause={component['cause']} | "
                  f"waiting={component.get('waiting', {}).get('delta')} "
                  f"backend={component['backend']['delta']} frontend={component['frontend']['delta']}")

    # v6.9.4: for EACH focus page type, split its own p75 rise into an internal
    # mix shift vs a genuine same-audience slowdown, so the role label reflects
    # what really happened (a section whose rise is mostly an internal India /
    # device / paid shift is NOT called 'the page slowed on its own').
    for _r in focus_list:
        _seg_df = df[df[PRIMARY_DIM].astype(str) == _r["segment"]]
        # v6.9.13: this focus page's OWN origin offload — the share of its requests
        # that hit origin, normal vs anomaly. Surfaced on the focus line only when
        # the page slowed on its own AND its origin share rose materially, so a
        # page-level TTFB regression can point at that page's own offload drop.
        if "origin_flag" in _seg_df:
            _m0, _m1 = _seg_df[LABEL_COL] == 0, _seg_df[LABEL_COL] == 1
            if _m0.any() and _m1.any():
                _os0 = float((_seg_df.loc[_m0, "origin_flag"] == "Y").mean()) * 100
                _os1 = float((_seg_df.loc[_m1, "origin_flag"] == "Y").mean()) * 100
                _r["origin_share"] = {"normal": round(_os0, 1),
                                      "anomaly": round(_os1, 1),
                                      "delta": round(_os1 - _os0, 1)}
        _split = focus_regression_split(_seg_df, TIMER_COL, LABEL_COL, abs_floor_ms=EFFECT_FLOOR_MS)
        _r["genuine_regression"] = _split["genuine_regression"]
        _r["subcomp_mix_ms"] = _split["mix_effect_ms"]
        _r["genuine_within_ms"] = _split["within_effect_ms"]
        # v6.9.9: if a new/unbaselined segment dominates THIS focus's anomaly
        # traffic, the DFL cannot reweight it and its heavy load leaks into the
        # focus's "within" — so an apparent self-regression here is unconfirmed.
        # Suppress the genuine-regression claim (and, below, the release-audit
        # recommendation and verdict) rather than chase a code change that the
        # evidence does not support.
        _ov = new_segment_focus_share(_seg_df, new_segments, LABEL_COL)
        _r["new_traffic_overlap"] = _ov
        if _r["genuine_regression"] and _ov["contaminated"]:
            _r["genuine_regression"] = False
            _r["genuine_regression_suppressed"] = True
        # v6.9.5: for a GENUINE regression, probe whether the page got heavier
        # (content/third-party change) or stayed the same weight (execution/infra).
        if _r["genuine_regression"] and METRIC_PROFILE.get("resource_focus"):
            # named page types use the per-metric floors (requestcount 5%,
            # byte-weight 10%); the heterogeneous 'other' bucket keeps the
            # stricter uniform floor to avoid false 'got heavier' calls.
            _floors = None if _r["segment"] == "other" else RESOURCE_FLOORS
            _r["resource_probe"] = resource_probe(
                _seg_df, METRIC_PROFILE["resource_focus"], LABEL_COL,
                rel_floor=RESOURCE_FLOOR_OTHER, floors=_floors)

    # v6.9.9: a new segment concentrated in a focus makes the whole within signal
    # suspect. `traffic_source_suspect` gates the release-audit / real-user
    # playbook actions and surfaces a "verify the traffic source first" action.
    traffic_source_suspect = any((r.get("new_traffic_overlap") or {}).get("contaminated")
                                 for r in focus_list)
    # verdict downgrade (Phase 3) only when the SOLE focus lost its genuine-
    # regression claim to contamination — the exact case that would otherwise be
    # mislabelled a local regression.
    verdict_within_suspect = bool(len(focus_list) == 1
                                  and focus_list[0].get("genuine_regression_suppressed"))

    print(f"\nfocus sections ({len(focus_list)}):")
    for r in focus_list:
        role=("share+regression" if r["gained_share"] and r["self_regressed"]
              else "share-gain" if r["gained_share"] else "self-regression")
        print(f"   {r['segment']:<22} score={r['contribution_score']:<7} [{role}] "
              f"share {r['share_normal_pct']}->{r['share_anomaly_pct']}%  "
              f"p75 {r['p75_normal']}->{r['p75_anomaly']}")
    if focus_selection["additional_count"]:
        print(f"   (+{focus_selection['additional_count']} more: {focus_selection['additional_segments']})")
    if coverage:
        print(f"coverage: focus explains {int(round(coverage['coverage_ratio']*100))}% of the "
              f"p75 change (sufficient={coverage['sufficient']})")
    if other_watch["flagged"]:
        print(f"[watch] 'other' bucket degraded: p75 +{other_watch['p75_delta_ms']}ms")

    # v4: within-regression is per-focus; compute for the primary focus (kept for compatibility)
    within_flags=composite_verdict_flags(focus)
    # v6.9.2: the focus's raw p75 rise includes sub-composition (more paid /
    # low-memory traffic within it). Only call it a genuine regression when the
    # composition-controlled interacted decomposition ALSO shows a material
    # within effect — otherwise the rise is a mix shift, not a page slowdown.
    # v6.9.9: when the sole focus's within is contaminated by an unbaselined new
    # segment, treat within as non-material for the VERDICT (flips e.g.
    # mix_shift_with_local_regression -> traffic_mix_shift and drops the "became
    # genuinely slower" summary). The raw decomposition ms are kept for the body,
    # which carries the contamination caveat instead.
    verdict_materiality = ({**materiality, "within_material": False}
                           if verdict_within_suspect else materiality)
    within_flags["within_regression"] = bool(
        within_flags["within_regression"] and verdict_materiality.get("within_material"))
    if focus:
        print(f"primary focus within-regression: {within_flags['within_regression']} "
              f"(median Δ={within_flags['focus_median_delta_ms']}ms, p75 Δ={within_flags['focus_p75_delta_ms']}ms)")


    # Cell 9 — Step D+E: audience behavior signals + delivery-layer health
    behavior_overall = behavior_signals(df, LABEL_COL)
    behavior_focus   = behavior_signals(focus_df, LABEL_COL)
    print("new-visitor influx — overall:", behavior_overall["new_visitor_influx"],
          "| focus segment:", behavior_focus["new_visitor_influx"])

    delivery = delivery_health(df, LABEL_COL)
    print("delivery verdict:", delivery["verdict"], delivery["issues"] or "")
    for m, v in delivery["metrics"].items():
        print(f"   {m}: {v['normal']} -> {v['anomaly']}")


    # Cell 10 — Step F: models as evidence (skipped when nothing to explain)
    fingerprint, drivers = None, None
    if severity not in ("none", "improved"):
        fingerprint = window_classifier_fingerprint(df, CATEGORICAL, LABEL_COL)
        print(f"composition fingerprint — holdout AUC={fingerprint['holdout_auc']} "
              f"(gate {'passed' if fingerprint['gate_passed'] else 'FAILED — windows statistically similar'})")
        for f_ in fingerprint["fingerprint"][:6]:
            print(f"   {f_['feature']:<38} share {f_['share_normal_pct']}% -> "
                  f"{f_['share_anomaly_pct']}%")
        drivers = timer_regressor_drivers(df, CATEGORICAL, DELIVERY_NUMERIC,
                                          TIMER_COL, LABEL_COL, ARTIFACT_MS)
        print(f"\nLCP drivers — regressor R2={drivers['train_r2']}, "
              f"predicted window shift={drivers['predicted_shift_pct']}%")
        for d_ in drivers["drivers"][:8]:
            print(f"   {d_['feature']:<38} {d_['direction']:<9} "
                  f"median {d_['value_median_normal']} -> {d_['value_median_anomaly']}")
    else:
        print("severity gate: models skipped")

    # v3: separate causal driver candidates from associated symptoms (endogenous
    # indicators of *who* is visiting, not reasons the site slowed down)
    SYMPTOM_FEATURES = {"cacherate", "cdncacherate", "transferbyte", "bodysize",
                        "requestcount", "landingpage", "referrer_present", "paidmedia"}
    driver_candidates, associated_symptoms = [], []
    if drivers:
        for d_ in drivers["drivers"]:
            base = d_["feature"].split("_")[0]
            target = (associated_symptoms
                      if (d_["feature"] in SYMPTOM_FEATURES or base in SYMPTOM_FEATURES)
                      else driver_candidates)
            target.append(d_)
        print("\ncausal driver candidates:", [d_["feature"] for d_ in driver_candidates][:5])
        print("associated symptoms (NOT causes):", [d_["feature"] for d_ in associated_symptoms][:5])


    # Cell 11 — Step G: findings JSON + verdict (single source of truth)  [v3]
    from datetime import datetime, timezone

    verdict_code, verdict_sentence = select_verdict(
        severity, decomp[PRIMARY_DIM], localization, behavior_focus, delivery,
        outliers, within_flags=within_flags,
        focus_selection=focus_selection, coverage=coverage, materiality=verdict_materiality,
        delivery_relevant=METRIC_PROFILE.get("delivery_relevant", True))
    # v6.9.32: resolve the ONE authoritative cause-layer (see resolve_primary_cause)
    # and reconcile the verdict SENTENCE to it. We intentionally DO NOT change
    # verdict_code — it is an internal routing key the playbook matches on; changing
    # it ripples into match_playbook / the improved-no_action swap. Only the
    # customer-facing narrative is routed through primary_cause, which decouples the
    # Executive Summary / Monitoring / What-Did-Not-Change wording from verdict_code
    # and from delivery_health — the split that produced the delivery-vs-front-end
    # self-contradiction on paint metrics.
    primary_cause = resolve_primary_cause(
        component, delivery, METRIC_PROFILE.get("delivery_relevant", True))
    print(f"primary cause: layer={primary_cause['layer']} "
          f"is_delivery={primary_cause['is_delivery']} (source={primary_cause['source']})")
    # v6.9.21 (#5) + v6.9.32: when select_verdict said 'delivery_regression' (from
    # delivery_health) but the resolved cause is NOT delivery, rewrite the sentence to
    # the real layer. Previously only the 'broad' case was handled, so a
    # frontend/nav_overhead cause slipped through as 'investigate delivery first'.
    if verdict_code == "delivery_regression" and not primary_cause["is_delivery"]:
        _pl = primary_cause["layer"]
        if _pl == "broad":
            verdict_sentence = ("The regression spans multiple layers — both waiting/delivery and "
                                "front-end rendering rose — so investigate both rather than delivery alone.")
        elif _pl == "frontend":
            verdict_sentence = ("Front-end rendering is the dominant layer of this rise — more than "
                                "waiting (delivery) or pre-request overhead — so investigate the front "
                                "end first, not CDN/origin.")
        elif _pl in ("nav_overhead", "backend"):
            verdict_sentence = ("The rise is dominated by pre-request overhead (redirects, DNS/TLS/"
                                "connection, service worker, client-hints restart), not the CDN/origin "
                                "response or the front end — investigate that first.")

    # v6.9.34 (#10a): unbaselined-influx gate. A metric change dominated by a SURGE of
    # new/low-baseline traffic (datacenter/bot/campaign) is a composition artifact, not a
    # genuine slowdown — the 2026-12-15 LCP (+4,767ms, 99% ISP-mix) and TBT (+894ms, 96%)
    # mis-reports. influx_decomposition reweights the anomaly window to the NORMAL
    # isp/country mix (the complement of quantile_decomposition, which excludes
    # unbaselined segments and so mis-books them as 'within'). Reclassify when >=60% of
    # the change (the line-2315 dominant-share convention) disappears at the normal mix
    # AND that is driven by genuinely unbaselined/surge segments (new_segment_probe logic,
    # NOT a baselined notable_shift — v6.9.9). 0.4-0.6 => caveat only, keep the verdict.
    # NEVER aborts delivery (v6.9.25); the within figure stays visible in the body.
    influx = influx_decomposition(df, dims=("isp", "country"), timer_col=TIMER_COL, label_col=LABEL_COL)
    influx_gate = None
    if (influx and severity not in ("none", "info", "improved")
            and abs(influx["total_delta_ms"]) >= SEVERITY_FLOOR_MS
            and influx["unbaselined_share_pct"] >= 20.0):
        if influx["mix_fraction"] >= 0.60:
            influx_gate = "reclassify"
        elif influx["mix_fraction"] >= 0.40:
            influx_gate = "caveat"
    if influx is not None:
        influx["gate"] = influx_gate
        # v6.9.35 (#10b): advisory — is this influx a known hosting/datacenter network?
        # Enriches the hypothesis/action only; never changes the verdict or a number.
        if influx_gate in ("reclassify", "caveat"):
            influx["datacenter"] = detect_datacenter_influx(df, influx, LABEL_COL)
    if influx_gate == "reclassify":
        verdict_code = "unbaselined_influx"
        _dw = {"isp": "network", "country": "region"}.get(influx["dim"], influx["dim"])
        _top = ", ".join(influx["unbaselined_top"][:2]) or "new segments"
        # number-free (v6.9.11): the ms/pct split lives in the influx fact, which binds.
        verdict_sentence = (
            f"Most of the change is a surge of new, low-baseline {_dw} traffic (led by "
            f"{_top}); at the normal traffic mix the metric barely moves, so this is a "
            f"composition shift, not a genuine site slowdown. Verify the traffic source "
            f"first — a large low-baseline influx from hosting/datacenter networks is "
            f"often non-human (bots, scrapers, synthetic monitoring, or paid-ad clicks).")
        primary_cause = {"layer": "influx", "is_delivery": False, "source": "influx_gate"}
        print(f"[#10a] influx gate RECLASSIFY: dim={influx['dim']} "
              f"mix_fraction={influx['mix_fraction']} unbaselined={influx['unbaselined_share_pct']}% "
              f"-> verdict=unbaselined_influx")

    def _label_movers(movers, dim):
        out = []
        for r in movers:
            r = dict(r)
            r["human_label"] = humanize_feature(f"{dim}_{r['segment']}", FEATURE_LABEL_OVERRIDES)
            r["token"] = page_token(r["segment"])          # ⟦PG:seg⟧ for the LLM to copy
            r["example_url"] = PAGE_GROUP_URLS.get(r["segment"])
            out.append(r)
        return out

    # customer-readable label per page group (used by the deterministic token renderer)
    PAGE_GROUP_LABELS = {}
    for r in primary_movers["share_movers"]:
        PAGE_GROUP_LABELS.setdefault(
            r["segment"], humanize_feature(f"{PRIMARY_DIM}_{r['segment']}", FEATURE_LABEL_OVERRIDES))
    for r in focus_list:
        PAGE_GROUP_LABELS[r["segment"]] = humanize_feature(
            f"{PRIMARY_DIM}_{r['segment']}", FEATURE_LABEL_OVERRIDES)

    def _label_focus(r):
        r=dict(r)
        r["human_label"]=humanize_feature(f"{PRIMARY_DIM}_{r['segment']}", FEATURE_LABEL_OVERRIDES)
        r["token"]=page_token(r["segment"])
        r["example_url"]=PAGE_GROUP_URLS.get(r["segment"])
        return r

    symptom_labels = ([humanize_feature(d_["feature"], FEATURE_LABEL_OVERRIDES)
                       for d_ in associated_symptoms] if drivers else [])

    timer_name = METRIC_PROFILE["display_name"]     # e.g. "Largest Contentful Paint"
    timer_abbrev = METRIC_PROFILE["abbrev"]
    # good/needs-improvement/poor rating of each window's p75
    p75_rating = {"normal": rate_value(METRIC_PROFILE, win["normal"]["p75"]),
                  "anomaly": rate_value(METRIC_PROFILE, win["anomaly"]["p75"])}
    findings = {
        "meta": {"metric": timer_name, "metric_abbrev": timer_abbrev, "profile": METRIC_PROFILE["profile_key"], "p75_rating": p75_rating, "rows": int(len(df)),
                 "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "stats_source": "sidecar_metadata" if source_meta else "csv_sample"},
        "headline": {
            "p75_normal": win["normal"]["p75"], "p75_anomaly": win["anomaly"]["p75"],
            "delta_ms": win["delta_p75_ms"], "delta_pct": win["delta_p75_pct"],
            "ci95": win["delta_p75_ci95"], "severity": severity, "rating_normal": p75_rating["normal"], "rating_anomaly": p75_rating["anomaly"], "abbrev": timer_abbrev,
            "transition_sentence": (
                f"{timer_name} p75 moved from {fmt_ms(win['normal']['p75'])} (normal window) to "
                f"{fmt_ms(win['anomaly']['p75'])} (anomaly window), a change of "
                f"{fmt_ms(win['delta_p75_ms'])} ({fmt_pct(win['delta_p75_pct'])}).")},
        "verdict": {"code": verdict_code, "sentence": verdict_sentence},
        "within_regression": within_flags,
        "focus_breakdown": focus_composition,
        "new_segments": new_segments,
        "traffic_source_suspect": traffic_source_suspect,
        "delivery_relevant": bool(METRIC_PROFILE.get("delivery_relevant", True)),
        "materiality": materiality,
        "segments": {
            "primary_dim": PRIMARY_DIM,
            "primary_share_movers": _label_movers(primary_movers["share_movers"][:5], PRIMARY_DIM),
            "focus_list": [_label_focus(r) for r in focus_list],
            "additional_count": focus_selection["additional_count"],
            "additional_segments": focus_selection["additional_segments"],
            "focus": (dict(focus,
                           human_label=humanize_feature(f"{PRIMARY_DIM}_{focus['segment']}", FEATURE_LABEL_OVERRIDES),
                           token=page_token(focus["segment"]),
                           example_url=PAGE_GROUP_URLS.get(focus["segment"]),
                           reason=focus.get("reason","primary problem section")) if focus else None),
            "drilldown": {d: _label_movers(t["share_movers"][:4], d)
                          for d, t in drilldown.items()}},
        "localization": localization,
        "behavior": behavior_focus | {"scope": (focus["segment"] if focus else "overall")},
        "delivery": delivery,
        "outliers": outliers,
        "decomposition": p75_decomp,
        "decomposition_mean": decomp[PRIMARY_DIM],
        "coverage": coverage,
        "other_watch": other_watch,
        "composition_fingerprint": ([{**f_, "human_label": humanize_feature(
            f_["feature"], FEATURE_LABEL_OVERRIDES)} for f_ in fingerprint["fingerprint"][:6]]
            if fingerprint and fingerprint["gate_passed"] else []),
        "performance_drivers": ([{**d_, "human_label": humanize_feature(
            d_["feature"], FEATURE_LABEL_OVERRIDES)} for d_ in driver_candidates[:6]]
            if drivers else []),
        "associated_symptoms": ([{**d_, "human_label": humanize_feature(
            d_["feature"], FEATURE_LABEL_OVERRIDES),
            "note": "indicator of audience change, not a performance cause"}
            for d_ in associated_symptoms[:6]] if drivers else []),
    }
    findings["segment_self_regressions"] = segment_self_regressions   # v6.9.16 (Gap 3)
    findings["component_attribution"] = component                     # v6.9.17 (Gap 2)
    findings["primary_cause"] = primary_cause                         # v6.9.32 (single cause)
    findings["influx"] = influx                                        # v6.9.34 (#10a): unbaselined-influx decomposition + gate
    # v6.9.38 (#10a follow-up): supersede the headline robust decomposition when the
    # influx gate RECLASSIFIED. An unbaselined datacenter/bot influx has NO normal-window
    # counterpart, so robust_decomp drops the isp axis under the common-support rule and
    # mis-books the influx as a 'within' (genuine-slowdown) effect — on the 2026-12-15 LCP
    # it read within=4,252 ms while the influx reweight (findings["influx"]) correctly read
    # mix=4,700 / within=67. The narrative (build_section_facts replaces the fact) and the
    # hypotheses (derive_hypotheses skips on _influx_reclass) already suppress that figure,
    # so NOTHING is mis-reported today — but the raw within still lived in
    # findings["decomposition"] AND in the json.dumps(findings) LLM prompt, a trap for any
    # future/downstream consumer (or the model) that reads it directly. Realign mix/within
    # to the influx reading (both share the same total_delta — the overall p75
    # normal->anomaly change — so mix+within still sums to the whole) and stamp it
    # superseded. Only on reclassify (primary_cause==influx); a caveat keeps robust intact.
    if primary_cause.get("layer") == "influx" and influx and isinstance(findings.get("decomposition"), dict):
        _dec = findings["decomposition"]
        _dec["superseded_by_influx"] = True
        _dec["superseded_reason"] = ("unbaselined influx has no normal-window counterpart; "
                                     "robust_decomp cannot reweight it, so its mix/within split "
                                     "is unreliable — mix/within below are realigned to the "
                                     "isp-level influx reweight; read findings['influx']")
        _dec["mix_effect_ms"] = influx.get("mix_effect_ms")
        _dec["within_effect_ms"] = influx.get("within_effect_ms")
    # v6.9.17 (Gap 2): materially GROWING regions (reuse new_segment_probe's vetted
    # growth detection — notable_shift / surge — not a 1pp nudge) gate the offload
    # action and name it. Empty here means no region grew -> no offload misfire.
    findings["growing_regions"] = [s for s in new_segments if s.get("dim") == "country"]
    # v5: attach Akamai-playbook remediation and findings-consistent hypotheses
    findings["remediation_playbook"] = match_playbook(findings, metric_key=METRIC_PROFILE["profile_key"])
    # v6.9.6: the metric did not degrade -> drop degradation actions (e.g. "investigate
    # delivery regression"); recommend only a genuine local regression if one exists.
    if verdict_code in ("improved", "no_action"):
        findings["remediation_playbook"] = local_regression_actions(findings)
    # v6.9.17 (Gap 2): route actions by the identified component cause (no-op when
    # cause is None). Fixes the offload misfire and adds the right layer's action.
    findings["remediation_playbook"] = route_actions_by_cause(findings, findings["remediation_playbook"])
    findings["hypotheses"] = derive_hypotheses(findings)

    # v6.1: Python pre-writes every load-bearing sentence so the model never has to
    # pick the right field out of the JSON (root cause of number misassignment)
    findings["narrative_facts"] = build_narrative_facts(findings)
    # v6.3: same sentences, grouped by the section that should contain them, so the
    # model places them instead of turning the keys into headings
    findings["section_facts"] = build_section_facts(findings)

    allowed_numbers = collect_numbers(findings)
    # example URLs contain digits that are references, not metrics — exclude from the number whitelist check
    findings_text = json.dumps(findings, indent=2, ensure_ascii=False, default=str)
    print(f"verdict={verdict_code} | severity={severity} | "
          f"{len(allowed_numbers)} numbers whitelisted | "
          f"{len(PAGE_GROUP_URLS)} example URLs ready")


    want_hypotheses = bool(findings.get("hypotheses"))
    required_sections = list(REQUIRED_SECTIONS)
    if want_hypotheses:
        required_sections.insert(4, "Hypotheses")
    prompt = build_llm_prompt_v63(findings_text, findings["section_facts"], want_hypotheses)
    allowed_numbers = build_allowed_numbers(findings, findings_text)
    metric_bindings = build_metric_bindings(findings)

    # v6.2 GUARD: anything we hand the model must pass our own validators, or the
    # model gets punished for obeying us and the retry loop can never converge.
    # (This is what caused the persistent '178.0 used with p75' rejections.)
    # covers narrative_facts, section_facts, playbook actions AND hypotheses —
    # v6.5 checked only narrative_facts, so a sentence living solely in
    # section_facts (the localization line) deadlocked every attempt
    # v6.9.25: a supplied-text wording bug must NOT silently suppress delivery of a
    # real anomaly. This gate used to raise, so a single degenerate fact sentence
    # (e.g. a flat-share "from 2.1% to 2.1%" line) aborted the whole run and a
    # critical FCP report was moved to failed/ and never emailed. Instead, drop the
    # offending sentences and re-check: if that clears it, run the LLM on the
    # sanitized facts; if a residual issue remains, ship the deterministic fallback.
    # Either way a report is always produced and delivered.
    force_fallback = False
    _bugs = self_check_supplied_text(findings, metric_bindings, allowed_numbers)
    if _bugs:
        print("[PIPELINE BUG] text supplied to the model fails our own gates:")
        for b in _bugs:
            print("   -", b)
        dropped = drop_failed_supplied_text(findings, _bugs)
        if dropped:
            print(f"[recover] dropped {len(dropped)} unsafe supplied sentence(s): {dropped}")
            # hypotheses may have changed; keep the section contract in step
            want_hypotheses = bool(findings.get("hypotheses"))
            required_sections = list(REQUIRED_SECTIONS)
            if want_hypotheses:
                required_sections.insert(4, "Hypotheses")
            findings_text = json.dumps(findings, indent=2, ensure_ascii=False, default=str)
            prompt = build_llm_prompt_v63(findings_text, findings["section_facts"], want_hypotheses)
        _bugs = self_check_supplied_text(findings, metric_bindings, allowed_numbers)
        if _bugs:
            print("[recover] residual supplied-text issues remain; shipping the deterministic fallback:")
            for b in _bugs:
                print("   -", b)
            force_fallback = True
        else:
            print("[recover] sanitized supplied text now passes all gates")
    else:
        print(f"self-check passed: {len(collect_supplied_text(findings))} supplied strings are gate-clean")
    playbook_actions = findings.get("remediation_playbook", [])
    focus_segments = [r["segment"] for r in (findings["segments"].get("focus_list") or [])]
    # same descriptive-vocabulary exemptions the self-check uses (segment-label
    # boundaries + resource-probe figures), applied to the model's output too.
    # v6.9.36 (#10a follow-up): include collect_influx_numbers so this stays a MIRROR
    # of self_check_supplied_text's supplied_literals (861fa74's invariant). #10a added
    # the influx figures to the self-check only, so the model's faithful echo of the
    # supplied influx fact ("4,700 ms ... traffic") was rejected by this very check and
    # every influx report fell back to the template. Stub sweeps never caught it (no LLM
    # draft to validate); only a real-LLM run exercises line `check_number_binding(cand ...)`.
    binding_preapproved = (LABEL_LITERAL_NUMBERS | collect_resource_numbers(findings)
                           | collect_influx_numbers(findings))

    best = {"score": None, "text": None, "num": None}
    report_md, report_source = None, "fallback_template"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if force_fallback:  # v6.9.25: supplied facts could not be fully sanitized
            break           # -> skip the LLM and emit the deterministic report below
        try:
            cand = call_llm(prompt)
        except Exception as e:
            print(f"[warn] LLM unavailable ({e}); using deterministic fallback")
            break

        # v6.1: absorb formatting variance BEFORE judging content
        cand = normalize_draft(cand)
        cand = inject_segment_urls(cand, PAGE_GROUP_URLS, PAGE_GROUP_LABELS, focus_segments)

        num        = validate_report_numbers_v61(cand, allowed_numbers)
        raw_feat   = [d_["feature"] for d_ in findings["performance_drivers"] if d_["feature"] in cand]
        causal_bad = check_causal_misuse_v6(cand, symptom_labels)
        scope_bad  = check_recommendation_scope(cand, playbook_actions)
        bind_bad   = check_number_binding(cand, metric_bindings, preapproved=binding_preapproved)
        degen_bad  = check_degenerate_comparison(cand)
        url_missing= verify_urls_present(cand, PAGE_GROUP_URLS, focus_segments)
        structure  = has_required_structure(cand)
        sections   = check_section_completeness(cand, required_sections)

        score = (score_draft(num, raw_feat, causal_bad, scope_bad, structure)
                 + 100 * len(bind_bad) + 80 * len(degen_bad) + 50 * len(url_missing)
                 + 90 * len(sections["missing"]) + 10 * len(sections["unexpected"]))
        if best["score"] is None or score < best["score"]:
            best = {"score": score, "text": cand, "num": num}

        blocking = bool(num["hard"] or raw_feat or causal_bad or scope_bad
                        or bind_bad or degen_bad or url_missing or not structure
                        or sections["missing"])
        if not blocking:
            clean = repair_soft_numbers(cand, num["soft"]) if num["soft"] else cand
            try:
                critic = parse_critic_response(
                    call_llm(build_critic_prompt(clean, findings_text), json_mode=True))
            except Exception as e:
                critic = {"pass": True, "issues": [], "severity": "none", "_skipped": str(e)}
            if critic.get("pass") or critic.get("severity") in ("none", "minor"):
                report_md, report_source = clean, f"llm+critic ({LLM_MODEL})"
                if critic.get("issues"):
                    print(f"[critic] minor issues noted: {critic['issues'][:2]}")
                break
            print(f"[attempt {attempt}] critic rejected (severity={critic.get('severity')}): "
                  f"{critic.get('issues', [])[:2]}")
            fixes = "; ".join(i.get("detail", "") for i in critic.get("issues", [])[:3])
        else:
            # v6.1: every blocking condition is now visible, including structure
            print(f"[attempt {attempt}] rejected — hard:{num['hard'][:3]} soft:{num['soft'][:3]} "
                  f"raw_feats:{raw_feat[:2]} symptom-as-cause:{causal_bad[:2]} "
                  f"out-of-scope:{scope_bad[:2]} number-binding:{bind_bad[:2]} "
                  f"degenerate:{degen_bad[:2]} url_missing:{url_missing[:2]} "
                  f"structure_ok:{structure} missing_sections:{sections['missing']} "
                  f"unexpected_sections:{sections['unexpected'][:3]}")
            # v6.3: show the head of the rejected draft so structure failures are
            # diagnosable from the log alone
            print("           draft head: " + " / ".join(cand.strip().splitlines()[:3])[:200])
            f_ = []
            if num["hard"]:   f_.append("remove numbers absent from findings: " + ", ".join(num["hard"][:5]))
            if bind_bad:      f_.append("wrong number for that metric — use narrative_facts: " + "; ".join(bind_bad[:3]))
            if degen_bad:     f_.append("both sides of the comparison are identical: " + "; ".join(degen_bad[:2]))
            if causal_bad:    f_.append("do not call these a driver/cause: " + ", ".join(causal_bad))
            if scope_bad:     f_.append("remove out-of-scope recommendations: " + ", ".join(scope_bad))
            if raw_feat:      f_.append("use human_label instead of raw field names: " + ", ".join(raw_feat[:3]))
            if not structure: f_.append("start with a '## Executive Summary' heading, plain Markdown, no code fences")
            if sections["missing"]:
                f_.append("add the missing sections: " + ", ".join(sections["missing"]))
            if sections["unexpected"]:
                f_.append("remove sections outside the contract: " + ", ".join(sections["unexpected"][:4]))
            fixes = "; ".join(f_)
        prompt += f"\n\nREVISE your previous draft with MINIMAL edits. Fix exactly: {fixes}"

    if report_md is None and best["text"] is not None and best["score"] < 100:
        report_md = repair_soft_numbers(best["text"], best["num"]["soft"])
        # v6.3: never ship an incomplete report — splice any missing section from the
        # deterministic reference so the playbook actions are always included
        findings["_token_fn"] = page_token
        reference = render_page_tokens(render_fallback_report_v5(findings),
                                       PAGE_GROUP_URLS, PAGE_GROUP_LABELS)
        gaps = check_section_completeness(report_md, required_sections)["missing"]
        if gaps:
            report_md = splice_missing_sections(report_md, reference, gaps)
            print(f"[repair] spliced missing sections from the deterministic report: {gaps}")
        report_source = f"llm best-of-{MAX_ATTEMPTS}+repaired ({LLM_MODEL})"
        print(f"[fallback] no fully clean draft; shipping best attempt (score={best['score']})")

    if report_md is None:
        findings["_token_fn"] = page_token
        report_md = inject_segment_urls(
            render_page_tokens(render_fallback_report_v5(findings), PAGE_GROUP_URLS, PAGE_GROUP_LABELS),
            PAGE_GROUP_URLS, PAGE_GROUP_LABELS, focus_segments)

    # final assertion: no focus section may ship without its example URL
    assert not verify_urls_present(report_md, PAGE_GROUP_URLS, focus_segments), "example URL missing"
    _final = check_section_completeness(report_md, required_sections)
    assert _final["complete"], f"report is missing sections: {_final['missing']}"
    print(f"report source: {report_source}\n")
    print(report_md)

    # v6.9.32: advisory cross-section cause-consistency check. NEVER aborts (v6.9.25):
    # a report is always shipped. A warning here means a section still disagrees with
    # the resolved primary_cause — the recurrence signal we want to catch at
    # generation time, not in a customer's inbox.
    _cc = check_cause_consistency(report_md, findings)
    if _cc:
        print(f"[CAUSE-CONSISTENCY WARN] sections disagree with primary_cause "
              f"(layer={primary_cause['layer']}, is_delivery={primary_cause['is_delivery']}):")
        for _c in _cc:
            print("   -", _c)


    # Cell 13 — Step I: email assembly + send (env-configured, DRY_RUN by default)
    # v6.9.32: the subject label follows the RESOLVED cause so it can no longer say
    # "delivery regression" when the body concluded front-end. verdict_code is kept
    # for routing; this only relabels the human-facing suffix.
    _subj_verdict = verdict_code.replace('_', ' ')
    if verdict_code == "delivery_regression" and not primary_cause["is_delivery"]:
        _subj_verdict = {"frontend": "front-end regression",
                         "nav_overhead": "pre-request overhead regression",
                         "backend": "pre-request overhead regression",
                         "broad": "multi-layer regression"}.get(primary_cause["layer"], "regression")
    email_subject = subject_prefix + (f"[{severity.upper()}] {timer_name} p75 "
                     f"{win['normal']['p75']} -> {win['anomaly']['p75']}ms "
                     f"({win['delta_p75_pct']:+}%) — {_subj_verdict}")
    email_plain = "\n".join([f"# {timer_name} anomaly report", "",
                              findings["headline"]["transition_sentence"], "",
                              report_md])
    email_html = md_to_html(email_plain)


    return {
        "report_md": report_md,
        "report_source": report_source,
        "email_subject": email_subject,
        "email_plain": email_plain,
        "email_html": email_html,
        "severity": severity,
        "verdict_code": verdict_code,
        "metric_name": METRIC_NAME,
        "findings": findings,
    }
