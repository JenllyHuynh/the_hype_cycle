"""CLI: chạy một cụm thí nghiệm trên nhiều seed block, lưu CSV và biểu đồ.

Ví dụ: python -m the_hype_cycle.main --cluster 1 --seeds 8 --out outputs
"""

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
    summary.to_csv(out / f"cluster{cluster}_median_summary.csv")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="The Hype Cycle ABM")
    ap.add_argument("--cluster", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--seeds", type=int, default=5, help="số seed block (0..n-1)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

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
