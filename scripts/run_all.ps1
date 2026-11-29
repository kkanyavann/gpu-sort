# run_all.ps1 -- build, run the correctness suite, then the full benchmark.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -MaxLog2 24   # quicker run
#
# Before the final run: plug in the laptop, set Windows power mode to
# "Best performance", close the browser and anything else using the GPU.
#
# CPU and GPU sorts run as two separate passes appended to the same CSV. In a
# single mixed pass the GPU sits idle for seconds while the CPU sorts run on
# large n, drops its clocks, and the first GPU reps of the next case come out
# several times slower. The GPU pass also uses more warm-up runs and reps so the
# median is not pulled by a rep taken while the clocks ramp back up.
param([int]$MaxLog2 = 27, [int]$Reps = 10, [int]$Warmup = 3, [int]$CpuReps = 3)

# Keep these lists in sync with src/registry.cpp (bin\bench.exe --list).
$cpuAlgos = "std_sort,cpu_radix,cpu_merge"
$gpuAlgos = "radix_naive,radix_opt,merge_naive,merge_opt,thrust"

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

Write-Host "`n=== benchmark 2^10 .. 2^$MaxLog2, CPU sorts ==="
& .\bin\bench.exe --algo $cpuAlgos --sizes "10:$MaxLog2" --dist all --cpu-reps $CpuReps --warmup 1 --out $csv
if ($LASTEXITCODE -ne 0) { throw "benchmark reported failures - see output above" }

Write-Host "`n=== benchmark 2^10 .. 2^$MaxLog2, GPU sorts ==="
& .\bin\bench.exe --algo $gpuAlgos --sizes "10:$MaxLog2" --dist all --reps $Reps --warmup $Warmup --out $csv
if ($LASTEXITCODE -ne 0) { throw "benchmark reported failures - see output above" }

Write-Host "`ndone -> $csv"
