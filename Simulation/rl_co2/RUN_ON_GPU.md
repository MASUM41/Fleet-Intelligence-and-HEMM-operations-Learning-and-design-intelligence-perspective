# Running the CO2-aware shootout on the lab PC (RTX 4060 / CUDA)

This is the **isolated exploratory** package. It does NOT touch
`rl_experiments/` or `analysis/rl/`. All output goes to `analysis/rl_co2/`.

Estimated time on the RTX 4060: **~3-8 minutes** for the full
4 methods x 5 seeds x 100k trips, versus ~40-60 min on CPU.

---

## 1. Setup (once)

```powershell
cd Simulation
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA 12.4 build for the RTX 4060 (AdaLovelace). Pick the newest cuXXX your driver supports.
pip install torch --index-url https://download.pytorch.org/whl/cu124

# core scientific stack
pip install "numpy>=1.26,<2.0" "pandas>=2.2,<3.0" "matplotlib>=3.9,<4.0"
```

Verify the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expect: True NVIDIA GeForce RTX 4060
```

If it prints `False`, your driver/CUDA mismatch — reinstall torch with the
matching `cuXXX` index (see https://pytorch.org/get-started/locally/).

---

## 2. Run the shootout (GPU)

```powershell
cd Simulation

# Hand-coded baselines first (fast, no GPU needed)
python -m rl_co2.run --method baselines --eval-configs 20

# Full RL shootout: 4 methods x 5 seeds x 100k trips, on CUDA
python -m rl_co2.run --method all --seeds 5 --trips 100000 --eval-every 10000 --workers 6 --device cuda
```

Notes
- `--workers 6` runs independent (method, seed) jobs in parallel processes.
  Each worker uses the single GPU; keep workers modest (4-8) so they do not
  starve it. On a 4060, 6 workers is a good balance.
- If VRAM or throughput is a problem, drop to `--workers 3`.
- For a quick sanity run before the full sweep:
  `python -m rl_co2.run --method c --seed 0 --trips 2000 --eval-every 1000 --eval-configs 4 --device cuda`

---

## 3. Generate the graphs (incl. fuel / CO2)

```powershell
python -m rl_co2.result_graphs
```

Writes to `analysis/rl_co2/graphs/`. The CO2-aware charts are:

- `11_co2_bar.png`          CO2 per trip, all methods (idle-aware)
- `12_fuel_vs_wait.png`     queue wait vs fuel (trend line)
- `13_co2_vs_baseline.png`  % CO2 reduction vs naive round-robin

Plus the standard reward/queue/heatmap/seed-spread charts (1-10), now with a
CO2 column in the heatmap and radar.

---

## 4. Optional: resume if interrupted

If the run stops partway, just re-run the same `--method all` command. Curve
files are overwritten per (method, seed), so only incomplete jobs effectively
cost time. To check progress:

```powershell
Get-ChildItem analysis\rl_co2\*_curve.csv | ForEach-Object {
  $last = (Get-Content $_.FullName | Select-Object -Last 1)
  "$($_.Name)  trips=$($last.Split(',')[2])"
}
```

A job is complete when `trips=100000`.

---

## Why GPU helps here

The surrogate environment is tiny (a few floats per step), so the bottleneck is
the 256-wide dueling Q-network update — exactly what a GPU accelerates. Expect
roughly an order-of-magnitude speedup over CPU for this workload.

---

## What this package changes vs the original

Only ONE thing: fuel/CO2 now include an **idle term** so they respond to the
dispatch policy.

`rl_co2/env.py`:
```
IDLE_L_PER_S = 0.003                      # ~10.8 L/h, matches Simulation/sim_logger.py
idle_seconds = wait + dump_wait + sl + sd + TURN_S   # scope (c): queue + service + turn
fuel         = max(0.05, traction_fuel + IDLE_L_PER_S * idle_seconds)
co2_kg       = fuel * 2.68
```

Reward is UNCHANGED (`r = -trip_duration_s / 100`). Everything else (env
arithmetic, hyperparameters, seeds, eval suite) is identical to
`rl_experiments/`, so results are directly comparable.
