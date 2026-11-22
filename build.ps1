# build.ps1 -- Windows build: produces bin\bench.exe
#
#   powershell -ExecutionPolicy Bypass -File build.ps1            # auto-detect GPU arch
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Arch sm_89
#
# Needs: NVIDIA driver, CUDA Toolkit (nvcc), Visual Studio Build Tools with the
# "Desktop development with C++" workload (nvcc uses cl.exe as host compiler).
param([string]$Arch = "")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# --- 1. GPU architecture ----------------------------------------------------
if (-not $Arch) {
    $smi = "$env:SystemRoot\System32\nvidia-smi.exe"
    if (-not (Test-Path $smi)) { $smi = "nvidia-smi" }
    $cap = (& $smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
    $Arch = "sm_" + $cap.Replace(".", "")
    Write-Host "GPU compute capability $cap -> -arch=$Arch"
}

# --- 2. MSVC environment (nvcc needs cl.exe on PATH) ------------------------
$vcvars = Get-ChildItem "C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue |
          Select-Object -First 1
if (-not $vcvars) { throw "vcvars64.bat not found - install VS Build Tools with the C++ workload." }

# --- 3. Compile -------------------------------------------------------------
$sources = @(
    "src\bench.cu", "src\registry.cpp",
    "src\common\data_gen.cpp", "src\common\checker.cpp",
    "src\cpu\cpu_sorts.cpp"
) + (Get-ChildItem "src\gpu\*.cu" | ForEach-Object { "src\gpu\" + $_.Name })

New-Item -ItemType Directory -Force bin | Out-Null
# /Zc:preprocessor: CCCL (Thrust) in recent CUDA versions refuses MSVC's traditional preprocessor.
$cmd = "`"$($vcvars.FullName)`" >nul && nvcc -O3 -std=c++17 -arch=$Arch -lineinfo -Iinclude " +
       "-Xcompiler /EHsc,/Zc:preprocessor " + ($sources -join " ") + " -o bin\bench.exe"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "build ok -> bin\bench.exe"
