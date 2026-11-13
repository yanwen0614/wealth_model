param(
    [string]$Preds, [string]$SourceRepo, [string]$Generation,
    [string]$Parquet, [string]$RawMarketDir = 'Z:/dev/kline/day',
    [string]$StatusDb = 'Z:/dev/quant_data_dev.db',
    [string]$IndexDir = 'Z:/prd/kline_index/day', [string]$PythonExe,
    [ValidateSet('F1','F2','F3','F4','F5','F6','F7','F8','F9','F10')][string]$Fold = 'F1',
    [string]$StudyPlan, [switch]$ReplayA,
    [switch]$Execute, [switch]$DryRun
)
$ErrorActionPreference = 'Stop'

function Invoke-HalfyearChild {
    param([string]$Exe, [string[]]$Argv, [string]$OutputDirectory, [string]$Tree)
    # Caller reserves a fresh directory; each file is exclusively created.
    foreach ($name in @('stdout.log', 'stderr.log', 'launcher.json', 'child_start.json')) {
        if (Test-Path -LiteralPath (Join-Path $OutputDirectory $name)) { throw 'Child output already exists' }
    }
    $record = [ordered]@{ argv = $Argv; executable = $Exe; start = [DateTimeOffset]::UtcNow.ToString('o') }
    $child = $null
    $oldPath = $env:PYTHONPATH
    $oldCudaVisible = $env:CUDA_VISIBLE_DEVICES
    try {
        $env:PYTHONPATH = $Tree
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $record.environment = @{ PYTHONPATH = $Tree; CUDA_VISIBLE_DEVICES = '-1' }
        # Start-Process concatenates ArgumentList; quote each literal argument for Windows CRT.
        $quoted = foreach ($arg in $Argv) {
            '"' + ([regex]::Replace(([regex]::Replace($arg, '(\\*)"', '$1$1\"')), '(\\+)$', '$1$1')) + '"'
        }
        $child = Start-Process -FilePath $Exe -ArgumentList $quoted -WorkingDirectory $Tree `
            -RedirectStandardOutput (Join-Path $OutputDirectory 'stdout.log') `
            -RedirectStandardError (Join-Path $OutputDirectory 'stderr.log') -PassThru
        $record.pid = $child.Id
        $startStream = [IO.File]::Open((Join-Path $OutputDirectory 'child_start.json'), [IO.FileMode]::CreateNew)
        try {
            $startBytes = [Text.Encoding]::UTF8.GetBytes(($record | ConvertTo-Json -Depth 10))
            $startStream.Write($startBytes, 0, $startBytes.Length)
        } finally { $startStream.Dispose() }
        $child.WaitForExit()
        $child.Refresh()
        $record.end = [DateTimeOffset]::UtcNow.ToString('o')
        $record.child_exit_code = $child.ExitCode
        $record.status = if ($null -eq $child.ExitCode) { 'INCOMPLETE' } else { 'EXITED' }
    } catch {
        $record.status = 'ERROR'
        $record.error = $_.Exception.Message
    } finally {
        $env:PYTHONPATH = $oldPath
        $env:CUDA_VISIBLE_DEVICES = $oldCudaVisible
        $path = Join-Path $OutputDirectory 'launcher.json'
        $stream = [IO.File]::Open($path, [IO.FileMode]::CreateNew)
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes(($record | ConvertTo-Json -Depth 10))
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
    }
    if ($record.status -ne 'EXITED') { return 1 }
    return [int]$record.child_exit_code
}

if ($MyInvocation.InvocationName -ne '.') {
    if ($Execute -and $DryRun) { throw 'Execute and DryRun are mutually exclusive' }
    if (!$Preds -or !$SourceRepo -or $Generation -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$') {
        throw 'Preds, SourceRepo and a safe single-segment Generation are required'
    }
    $tree = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
    $localPython = Join-Path $tree '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) { $PythonExe = $localPython }
    if (!$PythonExe -or !(Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw 'PythonExe is required' }
    # Python owns the generation; launcher logs use a separate exclusive sibling namespace.
    $base = Join-Path $tree 'tmp/halfyear_gate1_launch'
    foreach ($ancestor in @((Join-Path $tree 'tmp'), $base)) {
        if (Test-Path -LiteralPath $ancestor) {
            $item = Get-Item -LiteralPath $ancestor
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Reparse ancestor rejected' }
        }
    }
    [IO.Directory]::CreateDirectory($base) | Out-Null
    $output = Join-Path $base $Generation
    # Directory.CreateDirectory is not exclusive; mkdir via .NET CreateNew lock reserves name.
    $lock = [IO.File]::Open(($output + '.claim'), [IO.FileMode]::CreateNew)
    $lock.Dispose()
    if (Test-Path -LiteralPath $output) { throw 'Launcher generation already exists' }
    [IO.Directory]::CreateDirectory($output) | Out-Null
    $argv = @('-m', 'scripts.research.halfyear_gate1_run', '--preds', $Preds,
              '--source-repo', $SourceRepo, '--generation', $Generation,
              '--raw-market-dir', $RawMarketDir, '--status-db', $StatusDb, '--index-dir', $IndexDir)
    if ($Parquet) { $argv += @('--parquet', $Parquet) }
    $argv += @('--fold', $Fold)
    if ($StudyPlan) { $argv += @('--study-plan', $StudyPlan) }
    if ($ReplayA) { $argv += '--replay-a' }
    $argv += $(if ($Execute) { '--execute' } else { '--dry-run' })
    exit (Invoke-HalfyearChild -Exe $PythonExe -Argv $argv -OutputDirectory $output -Tree $tree)
}
