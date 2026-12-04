<#
.SYNOPSIS
    One-way sync source code from Git workspace (D:\) to Google Drive for Colab training.
    Excludes artifacts/, caches, and model weight files (.pt/.pth).
#>
param(
    [string]$TargetDir = "G:\My Drive\corn_leaf_project\linh_segmentation",
    [switch]$DryRun
)

$SourceDir = $PSScriptRoot
$DriveRoot = Split-Path -Path $TargetDir -Qualifier

if (-not (Test-Path $DriveRoot)) {
    Write-Error "Google Drive not found at ($DriveRoot). Start Google Drive for Desktop first."
    exit 1
}

if (-not $DryRun -and -not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

$RobocopyArgs = @(
    $SourceDir,
    $TargetDir,
    "/MIR",
    "/FFT",
    "/R:2",
    "/W:2",
    "/XD", "artifacts", "__pycache__", ".ipynb_checkpoints", ".git",
    "/XF", "*.pt", "*.pth", "*.ckpt", "*.log", "*.pyc"
)

if ($DryRun) {
    $RobocopyArgs += "/L"
    Write-Host "[DRY-RUN] Preview sync target: $TargetDir" -ForegroundColor Yellow
} else {
    Write-Host "Syncing source code to: $TargetDir" -ForegroundColor Cyan
}

& robocopy @RobocopyArgs
$rc = $LASTEXITCODE

if ($rc -ge 8) {
    Write-Error "Robocopy failed (exit code $rc)."
    exit $rc
}

Write-Host "Sync completed (robocopy exit code: $rc)." -ForegroundColor Green
exit 0
