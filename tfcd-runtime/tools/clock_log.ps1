# Record the host arrival of each stdout line without changing the guest's time base.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Launcher,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$Distribution = 'Ubuntu'
)
$ErrorActionPreference = 'Stop'
if (-not $Launcher.StartsWith('/')) { throw 'Specify the absolute Linux path to the launcher.' }
$path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
$stream = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew,
    [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
try {
    $writer = [System.IO.StreamWriter]::new($stream, [System.Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    try {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $hz = [System.Diagnostics.Stopwatch]::Frequency
        $writer.WriteLine("START $([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) $hz")
        wsl.exe --distribution $Distribution --exec /bin/bash $Launcher | ForEach-Object {
            $ticks = $sw.ElapsedTicks
            $time = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            $writer.WriteLine("$ticks $time $_")
            Write-Output $_
        }
        $code = $LASTEXITCODE
        $writer.WriteLine("END $($sw.ElapsedTicks) $([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) $code")
        if ($code -ne 0) { throw "Experiment stopped with exit code $code." }
    } finally { $writer.Dispose() }
} finally { $stream.Dispose() }
