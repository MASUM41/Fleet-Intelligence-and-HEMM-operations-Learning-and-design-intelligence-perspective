# run_gpu.ps1 — one-shot GPU run for the CO2-aware shootout (lab PC, RTX 4060)
# Usage (from Simulation/):
#   .\rl_co2\run_gpu.ps1
#
# Runs: baselines -> full RL shootout (CUDA) -> graphs.
# Output: analysis/rl_co2/  (does not touch analysis/rl/ or rl_experiments/)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")   # -> Simulation/

Write-Host "== device check ==" -ForegroundColor Cyan
python -c "import torch;print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

$device = "cuda"
$workers = 6

Write-Host "`n== baselines ==" -ForegroundColor Cyan
python -m rl_co2.run --method baselines --eval-configs 20

Write-Host "`n== full shootout: 4 methods x 5 seeds x 100k trips ==" -ForegroundColor Cyan
python -m rl_co2.run --method all --seeds 5 --trips 100000 --eval-every 10000 --workers $workers --device $device

Write-Host "`n== graphs ==" -ForegroundColor Cyan
python -m rl_co2.result_graphs

Write-Host "`nDone. See analysis/rl_co2/graphs/ (esp. 11_co2_bar.png, 12_fuel_vs_wait.png, 13_co2_vs_baseline.png)" -ForegroundColor Green
