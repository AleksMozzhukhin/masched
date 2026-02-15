param(
    [string]$Python = 'python',
    [string]$ReportPath = '',
    [int]$StrictTest = -1
)

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RootDir

$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
if ([string]::IsNullOrWhiteSpace($ReportPath)) {
    $ReportPath = Join-Path $RootDir ("merge_test_base_{0}.txt" -f $timestamp)
}
$LogDir = Join-Path $RootDir ("merge_test_base_{0}" -f $timestamp)
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$topologies = @(
    'data_examples\\corner'
#    'data_examples\\amres_exp10'
#    'data_examples\\ring_40'
)

#$numEnvOptions = @('1', '6', 'none')
$numEnvOptions = @('1', 'none')
$devices = @('cpu', 'cuda')
#$devices = @('cuda')
$defaultEpisodes = 200

$totalRuns = $topologies.Count * $devices.Count * $numEnvOptions.Count
$runIndex = 0

Add-Content -Path $ReportPath -Value ("Start: {0}" -f (Get-Date))
Add-Content -Path $ReportPath -Value "LogDir: $LogDir"
Add-Content -Path $ReportPath -Value ""

foreach ($topo in $topologies) {
    foreach ($device in $devices) {
        foreach ($numEnv in $numEnvOptions) {
            $runIndex++
            $percent = [int](($runIndex - 1) * 100 / $totalRuns)

            $runTag = ("{0}_dev-{1}_env-{2}" -f ($topo -replace '[\\/]', '_'), $device, $numEnv)
            $runName = "sweep_$runTag"
            $logFile = Join-Path $LogDir ("{0}.log" -f $runName)
            $errFile = Join-Path $LogDir ("{0}.err.log" -f $runName)
            $cfgPath = Join-Path $RootDir (Join-Path $topo 'config.yaml')

            $plotPeriod = 0
            if (Test-Path $cfgPath) {
                $ppLine = Select-String -Path $cfgPath -Pattern '^\s*plot_period\s*:' | Select-Object -First 1
                if ($ppLine -and $ppLine.Line -match 'plot_period\s*:\s*(\d+)') {
                    $plotPeriod = [int]$matches[1]
                }
            }

            $episodes = $defaultEpisodes
            if ($plotPeriod -gt 0 -and $episodes -lt ($plotPeriod * 2)) {
                # ensure at least two plot periods
                $episodes = $plotPeriod * 2
            }

            if ($StrictTest -ge 0) {
                $strictTest = $StrictTest
            } elseif ($plotPeriod -gt 0) {
                # default: strict each episode for correct interval logging
                $strictTest = 1
            } else {
                $strictTest = 0
            }

            Write-Progress -Id 1 -Activity "Sweep runs" -Status ("{0}/{1}: {2}" -f $runIndex, $totalRuns, $runName) -PercentComplete $percent
            Write-Progress -Id 2 -ParentId 1 -Activity "Current run" -Status ("Topology={0} Device={1} NumEnv={2}" -f $topo, $device, $numEnv) -PercentComplete 0

            $argList = @(
                '.\\main.py',
                (".\\{0}\\" -f $topo),
                '-n', $runName,
                '--device', $device,
                '--num-envs', $numEnv,
                '--episodes', $episodes
            )
            if ($strictTest -gt 0) {
                $argList += @('--strict-test', $strictTest)
            }

            Add-Content -Path $ReportPath -Value ("Run: {0}" -f $runName)
            Add-Content -Path $ReportPath -Value ("  Topology: {0}" -f $topo)
            Add-Content -Path $ReportPath -Value ("  Device: {0}" -f $device)
            Add-Content -Path $ReportPath -Value ("  NumEnv: {0}" -f $numEnv)
            Add-Content -Path $ReportPath -Value ("  Episodes: {0}" -f $episodes)
            Add-Content -Path $ReportPath -Value ("  StrictTest: {0}" -f $strictTest)
            Add-Content -Path $ReportPath -Value ("  Log: {0}" -f $logFile)
            Add-Content -Path $ReportPath -Value ("  Err: {0}" -f $errFile)

            # Ensure log files exist to avoid Select-String errors on failures
            New-Item -ItemType File -Force -Path $logFile | Out-Null
            New-Item -ItemType File -Force -Path $errFile | Out-Null

            $sw = [Diagnostics.Stopwatch]::StartNew()
            $exitCode = -1
            try {
                $proc = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -Wait -PassThru `
                    -RedirectStandardOutput $logFile -RedirectStandardError $errFile
                $exitCode = $proc.ExitCode
            } catch {
                Add-Content -Path $ReportPath -Value ("  ERROR: {0}" -f $_.Exception.Message)
            }
            $sw.Stop()

            $totalSec = [Math]::Round($sw.Elapsed.TotalSeconds, 3)

            $vecInit = 'n/a'
            $trainTime = 'n/a'

            $vecLine = $null
            if (Test-Path $logFile) {
                $vecLine = Select-String -Path $logFile -Pattern 'VEC_ENV_INIT_SEC=' | Select-Object -Last 1
            }
            if (-not $vecLine -and (Test-Path $errFile)) {
                $vecLine = Select-String -Path $errFile -Pattern 'VEC_ENV_INIT_SEC=' | Select-Object -Last 1
            }
            if ($vecLine -and $vecLine.Line -match 'VEC_ENV_INIT_SEC=([0-9.]+)') {
                $vecInit = $matches[1]
            }
            $trainLine = $null
            if (Test-Path $logFile) {
                $trainLine = Select-String -Path $logFile -Pattern 'TRAIN_TIME_SEC=' | Select-Object -Last 1
            }
            if (-not $trainLine -and (Test-Path $errFile)) {
                $trainLine = Select-String -Path $errFile -Pattern 'TRAIN_TIME_SEC=' | Select-Object -Last 1
            }
            if ($trainLine -and $trainLine.Line -match 'TRAIN_TIME_SEC=([0-9.]+)') {
                $trainTime = $matches[1]
            }

            Add-Content -Path $ReportPath -Value ("  ExitCode: {0}" -f $exitCode)
            Add-Content -Path $ReportPath -Value ("  WallTimeSec: {0}" -f $totalSec)
            Add-Content -Path $ReportPath -Value ("  TrainTimeSec: {0}" -f $trainTime)
            Add-Content -Path $ReportPath -Value ("  VecEnvInitSec: {0}" -f $vecInit)
            Add-Content -Path $ReportPath -Value ""

            Write-Progress -Id 2 -ParentId 1 -Activity "Current run" -Status "Completed" -PercentComplete 100
        }
    }
}

Write-Progress -Id 1 -Activity "Sweep runs" -Status "Done" -Completed
Write-Progress -Id 2 -Activity "Current run" -Completed

Add-Content -Path $ReportPath -Value ("End: {0}" -f (Get-Date))
Pop-Location
