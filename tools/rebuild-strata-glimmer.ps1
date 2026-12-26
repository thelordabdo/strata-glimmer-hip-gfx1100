<#
.SYNOPSIS
  Rebuild a custom strata-glimmer engine for AMD HIP (gfx1100 / RDNA3) from a Strata
  source checkout, and pack a runnable dist folder.

.DESCRIPTION
  This script:
    1. optionally applies a vision patch to the glimmer engine source (git apply),
    2. configures + builds strata-glimmer.exe for gfx1100 with the ROCm HIP SDK
       (dynamic hipBLAS / rocBLAS; the runtime closure is packed beside the exe),
    3. packs the exe together with the ROCm runtime closure (hipBLAS / rocBLAS /
       hipBLASLt DLLs, the gfx1100 kernel libraries, the kpack BLAS archive and the
       MSVC runtime) into dist\glimmer-gfx1100, mirroring the installed engine layout,
    4. verifies the result with --version (and --info when -ModelPath is given).

  It writes only inside the repository's build/ and dist/ folders. It never touches a
  running Strata install, a live/managed engine folder, or any system location, and it
  needs no administrator rights.

  Prerequisites (this script does not install them):
    - A Strata source checkout:      git clone https://github.com/Niko1221/Strata
    - Visual Studio 2022 with the MSVC C++ toolchain (vcvars64.bat).
    - CMake and Ninja available on PATH.
    - A ROCm HIP SDK for Windows (TheRock wheels). Point -RocmRoot at the SDK root -
      the folder that contains lib\llvm\bin\clang++.exe - or use the default in-repo
      layout <RepoRoot>\.rocm-win\Lib\site-packages\_rocm_sdk_devel.

.PARAMETER RepoRoot
  Strata source checkout root (the folder containing .git and engine\src\glimmer).
  Default: the parent of this script's folder (i.e. the script lives in <root>\tools).

.PARAMETER PatchFile
  Unified patch to apply with git apply. Default:
  <RepoRoot>\..\patches\glimmer-gfx1100-vision-log-v0.2.44.patch (skipped if absent,
  or if it no longer applies - the current tree is built as-is in that case).

.PARAMETER RocmRoot
  ROCm HIP SDK root: the folder containing lib\llvm\bin\clang++.exe.

.PARAMETER Vcvars
  Path to vcvars64.bat. Default: the VS 2022 Community location.

.PARAMETER ModelPath
  Optional GGUF used for a post-build --info check. No model is loaded for --version.

.PARAMETER Jobs
  Ninja parallelism. Default: 8.

.PARAMETER SkipPull
  Skip the informational git pull.

.EXAMPLE
  pwsh -NoProfile -ExecutionPolicy Bypass -File tools\rebuild-strata-glimmer.ps1

.EXAMPLE
  pwsh -NoProfile -ExecutionPolicy Bypass -File tools\rebuild-strata-glimmer.ps1 `
      -RepoRoot D:\src\Strata -RocmRoot D:\rocm\.rocm-win\Lib\site-packages\_rocm_sdk_devel

.NOTES
  Generic/community copy. Contains no personal paths, tokens or model locations.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$PatchFile,
    [string]$RocmRoot,
    [string]$Vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    [string]$ModelPath,
    [int]$Jobs = 8,
    [switch]$SkipPull
)

$ErrorActionPreference = 'Stop'
function Fail($m) { Write-Host "FAIL: $m" -ForegroundColor Red; exit 1 }
function Step($m) { Write-Host "==> $m" }

# --- resolve inputs -------------------------------------------------------------
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath) }
if (-not (Test-Path (Join-Path $RepoRoot '.git'))) { Fail "RepoRoot is not a Strata git checkout (no .git): $RepoRoot" }
if (-not (Test-Path $Vcvars)) { Fail "vcvars64.bat not found: $Vcvars  (pass -Vcvars)" }

$SrcDir  = Join-Path $RepoRoot 'engine\src\glimmer'
$BuildDir = Join-Path $RepoRoot 'build-glimmer-hip-gfx1100'
$DistDir  = Join-Path $RepoRoot 'dist\glimmer-gfx1100'
if (-not (Test-Path $SrcDir)) { Fail "glimmer engine source not found: $SrcDir" }

if (-not $RocmRoot) {
    $cand = Join-Path $RepoRoot '.rocm-win\Lib\site-packages\_rocm_sdk_devel'
    if (Test-Path (Join-Path $cand 'lib\llvm\bin\clang++.exe')) { $RocmRoot = $cand }
}
if (-not $RocmRoot -or -not (Test-Path (Join-Path $RocmRoot 'lib\llvm\bin\clang++.exe'))) {
    Fail "ROCm HIP SDK not found. Pass -RocmRoot <sdk root> (the folder containing lib\llvm\bin\clang++.exe), or place the TheRock venv at $RepoRoot\.rocm-win."
}
$RocmF   = $RocmRoot -replace '\\', '/'
$ClangXX = Join-Path $RocmRoot 'lib\llvm\bin\clang++.exe'
$Bitcode = "$RocmF/lib/llvm/amdgcn/bitcode"
$RocmBin = Join-Path $RocmRoot 'bin'

Step "Repo: $RepoRoot @ $(git -C $RepoRoot rev-parse --short HEAD) on '$(git -C $RepoRoot rev-parse --abbrev-ref HEAD)'"

if (-not $SkipPull) {
    Step "git pull --ff-only (informational; a patched tree may refuse - continuing)"
    git -C $RepoRoot pull --ff-only 2>&1 | ForEach-Object { Write-Host "    $_" }
    if ($LASTEXITCODE -ne 0) { Write-Host "    pull skipped (exit $LASTEXITCODE) - building current tree" -ForegroundColor Yellow }
}

# --- apply the patch (if present and applicable) --------------------------------
if (-not $PatchFile) { $PatchFile = Join-Path (Split-Path -Parent $RepoRoot) 'patches\glimmer-gfx1100-vision-log-v0.2.44.patch' }
if (Test-Path $PatchFile) {
    Step "git apply --check $(Split-Path $PatchFile -Leaf)"
    git -C $RepoRoot apply --check $PatchFile 2>&1 | ForEach-Object { Write-Host "    $_" }
    if ($LASTEXITCODE -eq 0) {
        Step "git apply (patch applies cleanly)"
        git -C $RepoRoot apply $PatchFile
        if ($LASTEXITCODE -ne 0) { Fail "git apply failed" }
    } else {
        Write-Host "    patch does NOT apply cleanly (already applied, or upstream moved) - building the current tree as-is." -ForegroundColor Yellow
    }
} else {
    Write-Host "    no patch file at $PatchFile - building the current tree as-is." -ForegroundColor Yellow
}

# --- configure + build (gfx1100 only) -------------------------------------------
Step "cmake configure + ninja build (gfx1100, target strata-glimmer, -j $Jobs)"
$BuildCmd = @"
call "$Vcvars" >nul || exit /b 1
cmake -G Ninja -S "$SrcDir" -B "$BuildDir" -DCMAKE_BUILD_TYPE=Release -DGLIMMER_VERSION=0.1.94 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "-DCMAKE_CXX_COMPILER=$ClangXX" "-DCMAKE_HIP_COMPILER=$ClangXX" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$RocmF" "-DCMAKE_PREFIX_PATH=$RocmF" "-DCMAKE_HIP_FLAGS=--rocm-path=$RocmF --rocm-device-lib-path=$Bitcode"
if errorlevel 1 exit /b 1
cmake --build "$BuildDir" --target strata-glimmer -j $Jobs
if errorlevel 1 exit /b 1
"@
$TmpBat = Join-Path $env:TEMP "rebuild-strata-glimmer-$PID.bat"
Set-Content -Path $TmpBat -Value $BuildCmd -Encoding ASCII
& cmd.exe /d /c $TmpBat 2>&1 | ForEach-Object { Write-Host "    $_" }
$BuildExit = $LASTEXITCODE
Remove-Item $TmpBat -ErrorAction SilentlyContinue
if ($BuildExit -ne 0) { Fail "build failed (exit $BuildExit)" }
$ExeBuilt = Join-Path $BuildDir 'strata-glimmer.exe'
if (-not (Test-Path $ExeBuilt)) { Fail "build did not produce $ExeBuilt" }

# --- pack dist ------------------------------------------------------------------
Step "Pack dist\glimmer-gfx1100"
if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }
New-Item -ItemType Directory -Force -Path "$DistDir\rocm\bin\rocblas\library", "$DistDir\rocm\bin\hipblaslt\library", "$DistDir\rocm\.kpack" | Out-Null
Copy-Item $ExeBuilt "$DistDir\strata-glimmer.exe" -Force

foreach ($p in 'amdhip64_*.dll', 'amd_comgr*.dll', 'rocm_kpack*.dll') {
    Get-ChildItem $RocmBin -Filter $p | ForEach-Object { Copy-Item $_.FullName "$DistDir\$($_.Name)" -Force }
}
# MSVC runtime beside the exe (derive the VC redist folder from -Vcvars)
$VCDir = Split-Path (Split-Path $Vcvars -Parent) -Parent      # <VS instance>\VC
$crt = Get-ChildItem (Join-Path $VCDir 'Redist\MSVC') -Recurse -Filter 'MSVCP140.dll' -ErrorAction SilentlyContinue |
       Where-Object { $_.FullName -match '\\x64\\' } | Select-Object -Last 1
if (-not $crt) { Fail "CRT (MSVCP140.dll) not found under $(Join-Path $VCDir 'Redist\MSVC')" }
foreach ($n in 'MSVCP140.dll', 'VCRUNTIME140.dll', 'VCRUNTIME140_1.dll') {
    if (Test-Path (Join-Path $crt.DirectoryName $n)) { Copy-Item (Join-Path $crt.DirectoryName $n) "$DistDir\$n" -Force }
}
# BLAS runtime + dependency closure, in rocm\bin
foreach ($n in 'hipblas.dll', 'rocblas.dll', 'libhipblaslt.dll', 'rocsolver.dll', 'libtensilelite-host.dll', 'origami.dll') {
    if (Test-Path (Join-Path $RocmBin $n)) { Copy-Item (Join-Path $RocmBin $n) "$DistDir\rocm\bin\$n" -Force }
}
# gfx1100 kernel libraries only (keeps the dist small), mirroring package_windows.py
Get-ChildItem (Join-Path $RocmBin 'rocblas\library') -Filter '*gfx1100*' |
    ForEach-Object { Copy-Item $_.FullName "$DistDir\rocm\bin\rocblas\library\$($_.Name)" -Force }
Get-ChildItem (Join-Path $RocmBin 'hipblaslt\library') -Filter '*gfx1100*' |
    ForEach-Object { Copy-Item $_.FullName "$DistDir\rocm\bin\hipblaslt\library\$($_.Name)" -Force }
$kpack = Join-Path $RocmRoot '.kpack\blas_lib_gfx1100.kpack'
if (Test-Path $kpack) { Copy-Item $kpack "$DistDir\rocm\.kpack\blas_lib_gfx1100.kpack" -Force }

# --- verify ---------------------------------------------------------------------
Step "Verify"
$Exe = Join-Path $DistDir 'strata-glimmer.exe'
$Ver = & $Exe --version 2>&1
if ($LASTEXITCODE -ne 0 -or "$Ver" -notmatch 'strata-glimmer') { Fail "--version failed: $Ver" }
Write-Host "    $Ver"
if ($ModelPath) {
    if (Test-Path $ModelPath) { $Info = & $Exe --info $ModelPath 2>&1; Write-Host "    $($Info | Select-Object -First 1)" }
    else { Write-Host "    -ModelPath not found, skipping --info: $ModelPath" -ForegroundColor Yellow }
}

$n  = @(Get-ChildItem $DistDir -Recurse -File).Count
$sz = [math]::Round(((Get-ChildItem $DistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "==> dist: $n files, $sz MB" -ForegroundColor Green
Write-Host "PASS: strata-glimmer rebuilt for gfx1100 and packed to $DistDir" -ForegroundColor Green
exit 0
