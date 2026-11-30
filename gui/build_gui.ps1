param(
    [ValidateSet("Release", "RelWithDebInfo")]
    [string]$Configuration = "Release",
    [string]$QtPrefix = "C:\Qt\6.8.0\msvc2022_64",
    [string]$VtkPrefix = "C:\1_Development\deps\VTK-ospray-install",
    [string]$VcpkgInstalled = "C:\1_Development\LatticeUrbanWind\build\vcpkg_installed\x64-windows",
    [string]$OsprayBin = "C:\1_Development\deps\ospray-2.12.0.x86_64.windows\bin",
    [string]$OidnBin = "C:\1_Development\deps\oidn-2.0.1.x64.windows\bin"
)

$ErrorActionPreference = "Stop"
$GuiRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $GuiRoot "build-msvc"
$OsprayRoot = Split-Path -Parent $OsprayBin
$OidnRoot = Split-Path -Parent $OidnBin
$Prefixes = @($QtPrefix, $VtkPrefix, $VcpkgInstalled, $OsprayRoot, $OidnRoot) | Where-Object { Test-Path $_ }
$ExtraBins = @($OsprayBin, $OidnBin, (Join-Path $VtkPrefix "bin"), (Join-Path $VcpkgInstalled "bin")) | Where-Object { Test-Path $_ }

cmake -S $GuiRoot -B $BuildDir -G "Visual Studio 17 2022" -A x64 `
    "-DCMAKE_PREFIX_PATH=$($Prefixes -join ';')" `
    "-DCOOLLBM_EXTRA_RUNTIME_DIRS=$($ExtraBins -join ';')" `
    -DBUILD_TESTING=ON
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $BuildDir --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

ctest --test-dir $BuildDir -C $Configuration --output-on-failure
exit $LASTEXITCODE
