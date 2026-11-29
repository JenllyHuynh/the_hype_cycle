# The Hype Cycle (ABM)

Mô phỏng agent-based về FOMO, lan truyền trend và đầu cơ bán lại. Đặc tả đầy đủ nằm trong `The_Hype_Cycle.md`.

## Cài đặt (Python >= 3.12)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Chạy thí nghiệm

```bash
python -m the_hype_cycle.main --cluster 1 --seeds 8 --out outputs   # A-D: media x celebrity
python -m the_hype_cycle.main --cluster 2 --seeds 8 --out outputs   # E-F: supply x reseller
python -m the_hype_cycle.main --cluster 3 --seeds 8 --out outputs   # G: hype vs quality
python -m the_hype_cycle.main --cluster 4 --seeds 8 --out outputs   # H: cùng adoption, khác động cơ
```

Mỗi lệnh ghi `clusterN_runs.csv`, bảng trung vị và biểu đồ (diffusion, market, retention) vào `--out`.

## Cấu trúc

```text
src/the_hype_cycle/
  config.py            dataclass cấu hình và giá trị pilot mặc định
  rng.py               RNG có khóa theo (block, stream, tick, agent) (§60)
  agents/              traits, state, bid, trade, sinh population (§5, §7)
  network/             small-world và exposure theo bậc từng agent (§9-10)
  events/              celebrity shock và social exposure (§10-13)
  market/              giá, scarcity, forecast/ROI, sổ lệnh thứ cấp, bảo toàn (§16-19, §28, §32-35)
  simulation/          engine 6 bước (§46), counterfactual FOMO (§26), lifecycle (§38-43)
  metrics/             TickMetrics, milestone, chỉ số dẫn xuất (§47-49)
  experiments/         builder cho 4 cụm (A-D, E-F, G, H)
  analysis/            statistics (contrast, bootstrap), sensitivity (sweep, ghép H), clustering (K-Means)
  visualization/       biểu đồ theo §63
  main.py              CLI
tests/                 Level-1 validation (§73) + test chỉ số, cohort, cụm thí nghiệm
```

## Ghi chú pilot

- Cụm 1 dùng kho 700 để adoption không chạm trần cung (kho 250-500 làm C và D cùng bão hòa).
- Cụm 2 mặc định multi-wave và `w_spec=30`. Mở bán một lần làm kho hết trước khi đà giá tăng nên đầu cơ gần như không khớp.
- Cụm 4: `c0_shock=0.85` ghép adoption tại t_e với profile preference trên seed pilot 100-103. Đánh giá bằng seed khác.
