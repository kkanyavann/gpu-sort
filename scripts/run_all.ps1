# run_all.ps1 -- build, run the correctness suite, then the full benchmark.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -MaxLog2 24   # quicker run
#
# Before the final run: plug in the laptop, set Windows power mode to
# "Best performance", close the browser and anything else using the GPU.
param([int]$MaxLog2 = 27, [int]$Reps = 5, [int]$CpuReps = 3)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

& "$root\build.ps1"

New-Item -ItemType Directory -Force results | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$csv = "results\bench_$stamp.csv"

Write-Host "`n=== correctness suite ==="
& .\bin\bench.exe --test
if ($LASTEXITCODE -ne 0) { throw "correctness suite failed - fix before benchmarking" }

Write-Host "`n=== environment ==="
nvidia-smi | Out-File -Encoding utf8 "results\bench_$stamp.nvidia-smi.txt"
nvcc --version | Out-File -Encoding utf8 "results\bench_$stamp.nvcc.txt"

Write-Host "`n=== benchmark 2^10 .. 2^$MaxLog2 ==="
& .\bin\bench.exe --sizes "10:$MaxLog2" --dist all --reps $Reps --cpu-reps $CpuReps --out $csv
if ($LASTEXITCODE -ne 0) { throw "benchmark reported failures - see output above" }

Write-Host "`ndone -> $csv"
