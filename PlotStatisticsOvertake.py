# ProtocolMetrics.py
# Metrics & plots to evaluate deadline-constrained communication protocols (e.g., SR-ARQ, AC-RLNC)
# Input format: delays arrays shaped (runs, T) or (T,), where each entry is either:
#   -1 (no packet generated/sent at that slot), or
#   >=0 integer delay (in slots) until arrival for a packet generated at that slot.
#
# Provided metrics (grounded in widely used literature KPIs):
#  1) Reliability within latency bound : P[T_k <= D]
#  2) Deadline Miss Ratio (DMR): 1 - Reliability@D
#  3) Completion-time distribution (CDF) for the k-th packet/DoF (RLNC decoding delay)
#  4) Age of Information (AoI): mean, p95, and time-averaged AoI curve
#
# Plotting is object-oriented (no pyplot global state leakage).

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from ProtocolBase import sr_arq_overtake, acrlnc_overtake
import matplotlib
matplotlib.use("TkAgg")  # or TkAgg
import matplotlib.pyplot as plt

seed = 5
np.random.seed(seed)

__all__ = [
    "protocol_metrics",
    "aoi_stats",
    "plot_reliability_latency",
    "plot_deadline_bars",
    "plot_aoi_time",
    "compare_protocols",
]

# ---------- core helpers ----------
def _arrival_slots_from_delays(delays_1d: np.ndarray) -> np.ndarray:
    """
    Convert per-slot delays (>=0 or -1) into absolute arrival slot indices (sorted).
    If a packet is 'sent' at slot i and delay d>=0, it arrives at slot i+d.
    """
    n = int(delays_1d.shape[0])
    send_idx = np.nonzero(delays_1d >= 0)[0]
    if send_idx.size == 0:
        return np.empty(0, dtype=int)
    arr = send_idx + delays_1d[send_idx].astype(int)
    return np.sort(arr[(arr >= 0) & (arr < n)].astype(int))


def _k_completion_slot(arrival_slots: np.ndarray, k: int, n: int) -> int | None:
    """Return the slot when the k-th packet/DoF is received, else None."""
    if arrival_slots.size < k:
        return None
    return int(arrival_slots[k - 1])


# ---------- AoI ----------
def _aoi_series(delays_1d: np.ndarray) -> np.ndarray:
    """
    Discrete-time AoI over 0..n-1.
    AoI at slot t is t - (generation time of most recently received update by t).
    We assume an update is generated at every slot i with delays[i] >= 0,
    and received at slot i+delay[i].
    """
    n = int(delays_1d.shape[0])
    # Map arrival slot -> list of source generation times that arrive then
    gen_to_arrivals = {}
    for i, d in enumerate(delays_1d):
        if d >= 0:
            arr = i + int(d)
            if 0 <= arr < n:
                gen_to_arrivals.setdefault(arr, []).append(i)
    # latest generation time known by time t
    aoi = np.zeros(n, dtype=float)
    last_gen = None
    for t in range(n):
        if t in gen_to_arrivals:
            # if multiple arrive at the same slot, take the freshest (max gen time)
            last_gen = max(gen_to_arrivals[t])
        if last_gen is None:
            aoi[t] = float(t)  # no info yet → age grows from 0
        else:
            aoi[t] = float(t - last_gen)
    return aoi


def aoi_stats(delays, *, Tslots: int):
    """
    Compute AoI statistics.
    delays: shape (R, T) or (T,) integer array of per-slot delays (>=0) or -1.
    Returns dict with mean AoI, p95 AoI, and AoI averaged over runs as a function of slot.
    """
    d = np.asarray(delays)
    if d.ndim == 1:
        d = d[None, :]
    assert d.shape[1] == int(Tslots), "T dimension mismatch"
    A = np.vstack([_aoi_series(d[r]) for r in range(d.shape[0])])  # runs x T
    return {
        "mean_aoi": float(A.mean()),
        "p95_aoi": float(np.percentile(A, 95)),
        "mean_aoi_over_time": A.mean(axis=0),  # length T
    }


# ---------- main metrics ----------
def protocol_metrics(delays, *, Tslots: int, k_required: int, danger_last: int):
    """
    delays: (R, T) or (T,) with per-slot delays (>=0) or -1.
    Returns core metrics including reliability@deadline, DMR, and completion-time stats.
    """
    d = np.asarray(delays)
    if d.ndim == 1:
        d = d[None, :]
    R, n = d.shape
    assert n == int(Tslots), "T dimension mismatch"
    D = n - int(danger_last)  # bail deadline slot (must arrive strictly before this to bail)

    t_comp = np.full(R, np.inf)  # k-completion time per run
    for r in range(R):
        arr = _arrival_slots_from_delays(d[r])
        t = _k_completion_slot(arr, k_required, n)
        if t is not None:
            t_comp[r] = t

    # reliability at deadline, DMR, and conditional stats
    ok = t_comp < D
    rel_at_D = float(np.mean(ok))
    dmr = 1.0 - rel_at_D
    succ_times = t_comp[ok]
    comp_mean = float(np.mean(succ_times)) if succ_times.size else float("nan")
    comp_p95 = float(np.percentile(succ_times, 95)) if succ_times.size else float("nan")

    # reliability–latency curve: CDF of completion times
    taus = np.arange(n, dtype=int)
    cdf = np.array([(t_comp <= tau).mean() for tau in taus])

    # AoI (overall)
    aoi = aoi_stats(d, Tslots=n)

    return {
        "deadline_slot": int(D),
        "reliability_at_deadline": rel_at_D,   # URLLC-style KPI
        "DMR": dmr,                            # deadline miss ratio
        "completion_mean": comp_mean,          # conditional on success
        "completion_p95": comp_p95,            # conditional on success
        "cdf_taus": taus,
        "cdf_values": cdf,
        "aoi_mean": aoi["mean_aoi"],
        "aoi_p95": aoi["p95_aoi"],
        "aoi_time_mean": aoi["mean_aoi_over_time"],
        "runs": int(R),
        "Tslots": int(n),
        "k_required": int(k_required),
        "danger_last": int(danger_last),
    }


# ---------- plotting (OO style; no pyplot state leakage) ----------
def plot_reliability_latency(metrics_dicts, labels, *, show_deadline=True):
    """
    metrics_dicts: list of metrics dicts from protocol_metrics
    labels: list of strings with same length
    """
    fig, ax = plt.subplots(figsize=(8, 3.75))
    for m, lab in zip(metrics_dicts, labels):
        ax.plot(m["cdf_taus"], m["cdf_values"], label=f"{lab}", linewidth=3)
    if show_deadline:
        D = metrics_dicts[0]["deadline_slot"]
        ax.axvline(D, linestyle="--", color="k", alpha=0.75)
        ax.text(D, 0.02, f" deadline D={D}", rotation=90, va="bottom", ha="left")
    k_required = metrics_dicts[0]["k_required"]
    ax.set_xlabel(r"Time Slots $t$")
    ax.set_ylabel(fr"Reliability $Pr[T_{{{k_required}}} \leq t]$")
    ax.set_xlim(60, metrics_dicts[0]["Tslots"])
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig, ax


def plot_deadline_bars(metrics_dicts, labels):
    fig, ax = plt.subplots(figsize=(6, 4))
    rels = [m["reliability_at_deadline"] for m in metrics_dicts]
    dmrs = [m["DMR"] for m in metrics_dicts]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, rels, width=w, label="Reliability@D")
    ax.bar(x + w/2, dmrs, width=w, label="DMR")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    return fig, ax


def plot_aoi_time(metrics_dicts, labels):
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, lab in zip(metrics_dicts, labels):
        ax.plot(m["aoi_time_mean"], label=f"{lab}  (mean={m['aoi_mean']:.1f}, p95={m['aoi_p95']:.1f})")
    ax.set_xlabel("Slot")
    ax.set_ylabel("AoI (slots)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig, ax


# ---------- convenience runner ----------
def compare_protocols(sr_delays, rlnc_delays, *, Tslots, k_required, danger_last,
                      labels=("SR-ARQ", "AC-RLNC")):
    sr_m = protocol_metrics(sr_delays, Tslots=Tslots, k_required=k_required, danger_last=danger_last)
    rl_m = protocol_metrics(rlnc_delays, Tslots=Tslots, k_required=k_required, danger_last=danger_last)

    figs = []
    figs.append(plot_reliability_latency([sr_m, rl_m], list(labels))[0])
    figs.append(plot_deadline_bars([sr_m, rl_m], list(labels))[0])
    figs.append(plot_aoi_time([sr_m, rl_m], list(labels))[0])
    return {"SR-ARQ": sr_m, "AC-RLNC": rl_m}, figs


def main():
    # ---------- knobs (edit here) ----------
    T = 160           # total time slots
    RTT = 8           # protocol RTT
    runs = 1000       # repetitions for statistics
    steps = 10        # erasure sweep steps used by your generators
    k_required = 25 # messages required to bail
    computed_deadline = 110 # computed deadline slot (from simulation ArcOvertakeSim.py)
    danger_last = T-computed_deadline # "too-late" window size in slots T-deadline (deadline = 110)
    # --------------------------------------
    load_sim = True  # if True, loads pre-generated delays from disk instead of simulating
    print(f"Generating delays: T={T}, RTT={RTT}, runs={runs}, k_required={k_required}, deadline slot={T-danger_last}")

    # AC-RLNC ( if a figure didn't save, turn th change the load_sim to True and move the "filename" folder form MH_NC/Results to MH_NC/PastResults (loads form disk) and run)
    rl = acrlnc_overtake(T=T, RTT=RTT, p_num=k_required, filename='OT', n=runs, steps=steps, load= load_sim)
    
    # SR-ARQ
    sr = sr_arq_overtake(T=T, RTT=RTT, p_num=k_required, n=runs, steps=steps)


    # Compute metrics & create three figures (reliability-latency, bars, AoI)
    metrics, figs = compare_protocols(sr, rl, Tslots=T, k_required=k_required, danger_last=danger_last)

    # Optional: print a few headline numbers
    for name, m in metrics.items():
        print(f"\n{name} metrics:")
        for k in ("reliability_at_deadline","DMR","completion_mean","completion_p95","aoi_mean","aoi_p95","deadline_slot"):
            print(f"  {k}: {m[k]}")


    # --- Show the plots (savefig lines are commented as requested) ---
    figs[0].savefig(f"reliability_latency.pdf", bbox_inches="tight", format="pdf")
    #figs[1].savefig("deadline_bars.pdf", bbox_inches="tight", format="pdf")
    #figs[2].savefig("aoi_time.pdf", bbox_inches="tight", format="pdf")
    plt.show()

if __name__ == "__main__":
    main()
