"""Run experiment clusters across seed blocks and save CSVs and plots"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analysis.statistics import interaction_contrast, paired_contrast
from .experiments import (
    cluster1_social_x_celebrity,
    cluster2_scarcity_x_reseller,
    cluster3_hype_vs_quality,
    cluster4_same_adoption,
)
from .metrics import derive
from .simulation.engine import SimulationEngine
from .visualization import plot_diffusion, plot_market, plot_retention

BUILDERS = {
    1: cluster1_social_x_celebrity,
    2: cluster2_scarcity_x_reseller,
    3: cluster3_hype_vs_quality,
    4: cluster4_same_adoption,
}


def run_cluster(cluster: int, seeds: list[int], out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    first: dict = {}
    for seed in seeds:
        for name, cfg in BUILDERS[cluster](seed).items():
            res = SimulationEngine(cfg).run()
            rows.append({"cell": name, **derive(res, cfg)})
            if seed == seeds[0]:
                first[name] = (res, cfg)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"cluster{cluster}_runs.csv", index=False)

    for name, (res, cfg) in first.items():
        plot_diffusion(res, cfg, str(out / f"c{cluster}_{name}_diffusion.png"), name)
        plot_market(res, cfg, str(out / f"c{cluster}_{name}_market.png"), name)
    plot_retention({k: v[0] for k, v in first.items()}, str(out / f"c{cluster}_retention.png"))

    summary = df.drop(columns=["block_seed"]).groupby("cell").median(numeric_only=True)
    ms_cols = ["t_stockout", "t_roi_pass", "t_spec_fill", "t_resale_fill", "t_cash_breakpoint"]
    reach = df.groupby("cell")[ms_cols].agg(lambda x: float(x.notna().mean()))
    summary = summary.join(reach.add_prefix("reach_"))
    summary.to_csv(out / f"cluster{cluster}_median_summary.csv")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="The Hype Cycle ABM")
    ap.add_argument("--cluster", type=int, choices=[1, 2, 3, 4])
    ap.add_argument("--pilot", choices=["cluster2", "h", "h-eval", "i"], help="pilot 15 seed block (seed pilot 100-114, đánh giá 200-214)")
    ap.add_argument("--seeds", type=int, default=5, help="số seed block (0..n-1)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--locked", type=Path, default=None, help="file h_locked_pair.json cho --pilot h-eval")
    ap.add_argument("--axis", choices=["budget", "w_price"], default=None, help="trục sweep cho --pilot i")
    args = ap.parse_args()

    if args.pilot:
        from . import pilot

        args.out.mkdir(parents=True, exist_ok=True)
        pd.set_option("display.width", 250, "display.max_columns", 40)
        if args.pilot == "cluster2":
            df = pilot.pilot_cluster2()
            df.to_csv(args.out / "pilot_cluster2_runs.csv", index=False)
            summ = pilot.summarize_cluster2(df)
            summ.to_csv(args.out / "pilot_cluster2_summary.csv", index=False)
            print(summ.to_string(index=False))
        elif args.pilot == "h-eval":
            locked_path = args.locked or (args.out / "h_locked_pair.json")
            locked, runs, contrast, decomp, checks = pilot.run_h_eval_from_locked(args.out, locked_path)
            print("Locked pair:", locked)
            print(checks)
            print(decomp.to_string(index=False))
            print(contrast.to_string(index=False))
        elif args.pilot == "i":
            from . import experiment_i

            axes = [args.axis] if args.axis else list(experiment_i.AXES)
            summary, _ = experiment_i.run_experiment_i(args.out, axes)
            print(summary.groupby("axis")["n"].sum().rename("runs").to_string())
        else:
            grid, locked, _, contrast = pilot.run_h_pipeline(args.out)
            print("Locked pair:", locked)
            print(contrast.to_string(index=False))
        return
    if args.cluster is None:
        ap.error("cần --cluster hoặc --pilot")

    df = run_cluster(args.cluster, list(range(args.seeds)), args.out)
    pd.set_option("display.width", 200)
    if args.cluster == 1:
        piv = df.pivot(index="block_seed", columns="cell", values="post_shock_active_auc")
        print("Interaction (Active AUC):",
              interaction_contrast(*(piv[c].tolist() for c in
                                     ["A_baseline", "B_media", "C_celebrity", "D_media_celebrity"])))
    elif args.cluster == 4:
        piv = df.pivot(index="block_seed", columns="cell", values="post_shock_active_auc")
        print("H_shock - H_preference (Active AUC):",
              paired_contrast(piv["H_shock"].tolist(), piv["H_preference"].tolist()))
    print(df.drop(columns=["block_seed"]).groupby("cell").median(numeric_only=True).T)


if __name__ == "__main__":
    main()
