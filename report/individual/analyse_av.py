"""Generate supplementary evidence from the unchanged tracker on tuning seeds only.

Run from the repository root: python report/individual/analyse_av.py
Does not write to the runner's results directory.
"""
import collections
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/av")]
from av_lab import solution as S
from av_lab.rush_hour import RushHour, sigma_nominal
from av_lab.tracker import Config, Tracker, scans


def main():
    res = json.loads((ROOT / "src/av/results.json").read_text(encoding="utf-8"))
    cfg = Config(**res["C"]["chosen_config"])
    summary = {"configuration": "C-chosen", "split": "tuning", "densities": {}}
    example = None
    for density in ("normal", "dense"):
        gaps = collections.Counter()
        candidates = []
        for seed in res["seeds"]["tuning"]:
            env = RushHour(seed, density=density)
            tracker = Tracker(cfg, env.dt)
            outputs = []
            measurements = scans(env)
            for z, scores, ranges in measurements:
                active = [t for t in tracker.tracks if t["state"] == "confirmed"]
                high = np.flatnonzero(scores >= cfg.high)
                if active and len(high):
                    predicted = [S.kf_predict(t["x"], t["P"], env.dt, cfg.sigma_a) for t in active]
                    xs, ps = np.array([p[0] for p in predicted]), np.array([p[1] for p in predicted])
                    rs = np.array([np.eye(2) * (cfg.r_scale * sigma_nominal(r)) ** 2 for r in ranges[high]])
                    cost = S.mahalanobis_cost(xs, ps, z[high], rs, cfg.gate)
                    candidates.extend(np.sum(cost <= cfg.gate, axis=1).tolist())
                previous = {t["id"]: (t["hits"], t["time_since_update"]) for t in tracker.tracks}
                outputs.append(tracker.step(z, scores, ranges))
                for t in tracker.tracks:
                    old = previous.get(t["id"])
                    if old and t["hits"] > old[0]:
                        gaps[old[1] + 1] += 1
            if seed == res["seeds"]["tuning"][0] and density == "normal":
                example = env, outputs, measurements
        arr = np.asarray(candidates)
        resumed = sum(n for gap, n in gaps.items() if gap >= 2)
        summary["densities"][density] = {
            "seeds": res["seeds"]["tuning"],
            "matched_update_gap_histogram": dict(sorted(gaps.items())),
            "oru_eligible_updates": resumed,
            "oru_eligible_gap_median_steps": float(np.median(np.repeat(list(gaps), list(gaps.values()))[
                np.repeat(list(gaps), list(gaps.values())) >= 2])),
            "candidate_rows": int(arr.size),
            "fraction_rows_at_most_one_candidate": float(np.mean(arr <= 1)),
            "fraction_nonempty_rows_exactly_one_candidate": float(np.mean(arr[arr > 0] == 1)),
        }
    dest = ROOT / "report/individual"
    (dest / "analysis_tuning.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    env, outputs, measurements = example
    truth = env.ground_truth()
    reference = truth["pos"][356, np.flatnonzero(truth["ids"] == 14)[0]]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.3), sharex=True, sharey=True)
    for ax, k in zip(axes, [350, 355, 356, 358]):
        z, _, _ = measurements[k]
        if len(z):
            points = z - reference
            ax.scatter(points[:, 0], points[:, 1], s=12, color="#9ca3af", alpha=.55, label="LiDAR detections")
        for actor, color in [(14, "#15803d"), (7, "#0369a1")]:
            j = np.flatnonzero(truth["ids"] == actor)[0]
            p = truth["pos"][k, j] - reference
            ax.scatter(*p, s=90, marker="x", linewidth=2, color=color)
            ax.annotate(f"GT {actor}", p, xytext=(4, 8), textcoords="offset points", color=color, fontsize=9)
        for tid, x, _, _ in outputs[k]:
            if tid in (8, 15):
                p = x[:2] - reference
                ax.scatter(*p, s=95, facecolors="none", edgecolors="#c2410c", linewidth=1.6)
                ax.annotate(f"ID {tid}", p, xytext=(5, -13), textcoords="offset points", color="#c2410c", fontsize=9)
        ax.set_title(f"t = {k * env.dt:.1f} s")
        ax.grid(alpha=.2)
        ax.set_aspect("equal")
        ax.set_xlim(-5, 5)
        ax.set_ylim(-4, 4)
        ax.set_xlabel("World x offset (m)")
    axes[0].set_ylabel("World y offset (m)")
    fig.suptitle("C-chosen | tuning normal | seed 568132 | ID reassignment near actors 14 and 7", fontsize=12)
    fig.text(.5, .015, "Crosses: ground truth; orange circles: tracker output; gray dots: LiDAR. Origin: actor 14 at t=35.6 s.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .93))
    (dest / "img").mkdir(exist_ok=True)
    fig.savefig(dest / "img/id-switch-568132.png", dpi=130)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
