"""K-Means khám phá trên đặc trưng trước t_e (§64). Cụm là mô tả hành vi, không phải input."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics.collector import RunResult


def agent_features(result: RunResult, n_agents: int) -> pd.DataFrame:
    """Đặc trưng đếm theo agent, chỉ dùng giao dịch trước t_e. Agent chưa từng mua bị tách riêng."""
    t_e = result.t_e if result.t_e is not None else 10**9
    rows = np.zeros((n_agents, 5))
    for tr in result.trades:
        if tr.tick >= t_e:
            continue
        rows[tr.buyer_id, 0] += tr.purpose == "use"
        rows[tr.buyer_id, 1] += tr.purpose == "speculative"
        rows[tr.buyer_id, 4] += bool(tr.fomo_dependent)
        if tr.seller_id is not None:
            rows[tr.seller_id, 2] += 1
    if result.active_ticks_pre:
        rows[:, 3] = np.asarray(result.active_ticks_pre)
    df = pd.DataFrame(
        rows, columns=["use_buys", "spec_buys", "resales", "active_ticks", "fomo_buys"]
    )
    df["ever_bought"] = (df["use_buys"] + df["spec_buys"]) > 0
    return df


def cluster_agents(
    features: pd.DataFrame,
    k_range: range = range(2, 6),
    seed: int = 0,
) -> dict[str, object]:
    """Chuẩn hóa log1p + z-score, chọn k theo silhouette. Chỉ phân cụm nhóm đã từng mua."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    cols = ["use_buys", "spec_buys", "resales", "active_ticks", "fomo_buys"]
    buyers = features[features["ever_bought"]]
    out: dict[str, object] = {
        "n_buyers": int(len(buyers)),
        "n_never_bought": int((~features["ever_bought"]).sum()),
    }
    if len(buyers) < 30:
        out["status"] = "too_few_buyers"
        return out

    x = np.log1p(buyers[cols].to_numpy(dtype=float))
    sd = x.std(axis=0)
    keep = sd > 1e-12  # bỏ feature hằng, tránh chia cho 0
    if keep.sum() == 0:
        out["status"] = "no_variance"
        return out
    x = (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]

    scores: dict[int, float] = {}
    best_k, best_s, best_labels = None, -1.0, None
    for k in k_range:
        if k >= len(buyers):
            break
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        if len(set(labels)) < 2:
            continue
        s = float(silhouette_score(x, labels))
        scores[k] = s
        if s > best_s:
            best_k, best_s, best_labels = k, s, labels
    out["silhouette"] = scores
    if best_k is None:
        out["status"] = "no_valid_k"
        return out

    prof = buyers.assign(cluster=best_labels).groupby("cluster")[cols].mean()
    prof["share"] = buyers.assign(cluster=best_labels).groupby("cluster").size() / len(buyers)
    out.update(status="ok", k=best_k, profile=prof)
    return out
