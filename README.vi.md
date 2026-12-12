# The Hype Cycle (ABM)

Mô phỏng agent-based về FOMO, lan truyền trend và đầu cơ bán lại.

> **Bản thảo:** *The Hype Cycle: Agent-Based Simulation of FOMO, Trend Diffusion, and Speculative Resale* — Kim-Hue Huynh (2026).
>
> DOI Zenodo: [10.5281/zenodo.25110098](https://doi.org/10.5281/zenodo.25110098) (đã đặt trước, sẽ kích hoạt khi xuất bản).
>
> Bản tiếng Anh: [README.md](README.md)

## Cài đặt (Python >= 3.12)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Chạy thí nghiệm

```bash
python -m the_hype_cycle.main --cluster 1 --seeds 8 --out outputs/demo   # A-D: media x celebrity
python -m the_hype_cycle.main --cluster 2 --seeds 8 --out outputs/demo   # E-F: supply x reseller
python -m the_hype_cycle.main --cluster 3 --seeds 8 --out outputs/demo   # G: hype vs quality
python -m the_hype_cycle.main --cluster 4 --seeds 8 --out outputs/demo   # H: cùng adoption, khác động cơ

# Mặc định CLI: pilot seed 100-114, đánh giá H seed 200-214
python -m the_hype_cycle.main --pilot cluster2 --out outputs/pilot   # one-shot vs chia đợt x w_spec 12/30, kèm 4 mốc và phanh ngân sách
python -m the_hype_cycle.main --pilot h --out outputs/pilot         # quét ghép adoption + động cơ, khóa cặp, đánh giá seed mới
python -m the_hype_cycle.main --pilot h-eval --locked outputs/pilot/h_locked_pair.json --out outputs/h
python -m the_hype_cycle.main --pilot i --out outputs/i             # hai trục riêng, seed 300-314
python -m the_hype_cycle.main --pilot i --axis budget --out outputs/i
python -m the_hype_cycle.main --pilot i --axis w_price --out outputs/i
```

Các lệnh `--cluster` ghi `clusterN_runs.csv`, bảng trung vị và biểu đồ vào `--out`. Kết quả dùng trong paper nằm ở [`outputs/full_50`](outputs/full_50/). Batch đó dùng seed 0–49 cho Cụm 1–3, 100–114 cho pilot, 200–249 cho đánh giá H, 300–329 cho I và 0–14 cho robustness.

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
  analysis/            statistics (contrast, bootstrap), sensitivity (sweep, ghép H)
  visualization/       biểu đồ theo §63
  main.py              CLI
tests/                 Level-1 validation (§73) + test chỉ số, cohort, cụm thí nghiệm
```

## Ghi chú pilot

- Cụm 1 dùng kho 700 để adoption không chạm trần cung (kho 250-500 làm C và D cùng bão hòa).
- Cụm 2 mặc định multi-wave và `w_spec=30`. Mở bán một lần làm kho hết trước khi đà giá tăng nên đầu cơ gần như không khớp.
- Cụm 4: cặp đã khóa là (w_I=1.6, C_0=0.3) vs (w_I=1.0, C_0=0.75), ghép theo adoption tại t_e và chênh FOMO rate >= 0.30. Nhánh `*_eqw` đưa cả hai về w_I=1.3 từ t_e.
- Quy ước t_e: "đầu tick t_e" = cuối tick t_e-1. Adoption tại t_e, cohort retention và giao dịch "trước t_e" dùng cùng mốc này.
- Cửa sổ hậu shock của H là tick 30-69. `post_shock_price_drawdown` chỉ tính trong cửa sổ này. `auc_cohort_te + auc_new_adopters = post_shock_active_auc`.
- Experiment I: trục `budget` đổi cả tiền mặt lẫn chi phí giá (B ở mẫu số của c_price). Trục `w_price` chỉ đổi chi phí giá.
- Experiment I ghi `i_runs_budget.csv`, `i_runs_w_price.csv`, `i_summary.csv` và `i_contrasts.csv`. Nếu chạy từng trục vào cùng thư mục, hai bảng tổng hợp đọc cả kết quả trục đã lưu.

## Trích dẫn

Trích dẫn bản thảo bằng DOI [`10.5281/zenodo.25110098`](https://doi.org/10.5281/zenodo.25110098). Khi trích dẫn mã mô phỏng, ghi repo GitHub và commit đã dùng. [`CITATION.cff`](CITATION.cff) có thông tin trích dẫn cho cả hai.

## Giấy phép

- **Mã nguồn:** [MIT](LICENSE).
- **Bản thảo và hình đi kèm:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) nếu được kèm trong repo hoặc bản phát hành.
