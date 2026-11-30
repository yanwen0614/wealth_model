param(
    [string]$Preds, [string]$SourceRepo, [string]$Generation,
    [string]$Parquet, [string]$RawMarketDir = 'Z:/dev/kline/day',
    [string]$StatusDb = 'Z:/dev/quant_data_dev.db',
    [string]$IndexDir = 'Z:/prd/kline_index/day', [string]$PythonExe,
    [ValidateSet('F1','F2','F3','F4','F5','F6','F7','F8','F9','F10')][string]$Fold = 'F1',
    [string]$StudyPlan, [string]$Gate1Reference, [string]$Gate1ManifestSha256, [switch]$ReplayA,
    [switch]$Execute, [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
# Dot-sourcing defines the existing child-owner function; preserve this script's parameters.
$spec = @{ Preds = $Preds; SourceRepo = $SourceRepo; Generation = $Generation; Parquet = $Parquet;
           RawMarketDir = $RawMarketDir; StatusDb = $StatusDb; IndexDir = $IndexDir;
           PythonExe = $PythonExe; Execute = [bool]$Execute; DryRun = [bool]$DryRun }
$spec.Fold = $Fold
$spec.StudyPlan = $StudyPlan
$spec.Gate1Reference = $Gate1Reference
$spec.Gate1ManifestSha256 = $Gate1ManifestSha256
$spec.ReplayA = [bool]$ReplayA
. (Join-Path $PSScriptRoot 'halfyear_gate1_launch.ps1')
if ($spec.Execute -and $spec.DryRun) { throw 'Execute and DryRun are mutually exclusive' }
if (!$spec.Preds -or !$spec.SourceRepo -or $spec.Generation -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$') {
    throw 'Preds, SourceRepo and a safe single-segment Generation are required'
}
$tree = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$localPython = Join-Path $tree '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $localPython -PathType Leaf) { $spec.PythonExe = $localPython }
if (!$spec.PythonExe -or !(Test-Path -LiteralPath $spec.PythonExe -PathType Leaf)) { throw 'PythonExe is required' }
$base = Join-Path $tree 'tmp/four_arm_launch'
foreach ($ancestor in @((Join-Path $tree 'tmp'), $base)) {
    if (Test-Path -LiteralPath $ancestor) {
        if ((Get-Item -LiteralPath $ancestor).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Reparse ancestor rejected'
        }
    }
}
[IO.Directory]::CreateDirectory($base) | Out-Null
$output = Join-Path $base $spec.Generation
$claim = [IO.File]::Open(($output + '.claim'), [IO.FileMode]::CreateNew)
$claim.Dispose()
if (Test-Path -LiteralPath $output) { throw 'Launcher generation already exists' }
[IO.Directory]::CreateDirectory($output) | Out-Null
$argv = @('-m', 'scripts.research.four_arm_run', '--preds', $spec.Preds,
          '--source-repo', $spec.SourceRepo, '--generation', $spec.Generation,
          '--raw-market-dir', $spec.RawMarketDir, '--status-db', $spec.StatusDb, '--index-dir', $spec.IndexDir)
if ($spec.Parquet) { $argv += @('--parquet', $spec.Parquet) }
$argv += @('--fold', $spec.Fold)
if ($spec.StudyPlan) { $argv += @('--study-plan', $spec.StudyPlan) }
if ($spec.Gate1Reference) { $argv += @('--gate1-reference', $spec.Gate1Reference) }
if ($spec.Gate1ManifestSha256) { $argv += @('--gate1-manifest-sha256', $spec.Gate1ManifestSha256) }
if ($spec.ReplayA) { $argv += '--replay-a' }
$argv += $(if ($spec.Execute) { '--execute' } else { '--dry-run' })
exit (Invoke-HalfyearChild -Exe $spec.PythonExe -Argv $argv -OutputDirectory $output -Tree $tree)
