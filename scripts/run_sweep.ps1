param(
    [string]$Python = 'python',
    [string]$ReportPath = ''
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
Push-Location $RootDir

$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
if ([string]::IsNullOrWhiteSpace($ReportPath)) {
    $ReportPath = Join-Path $RootDir ("sweep_report_{0}.txt" -f $timestamp)
}
$LogDir = Join-Path $RootDir ("sweep_logs_{0}" -f $timestamp)
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$topologies = @(
    'data_examples\\corner',
    'data_examples\\amres_exp10',
    'data_examples\\ring_40'
)

$numEnvOptions = @('1', '6', 'none')
$devices = @('cpu', 'cuda')

Add-Content -Path $ReportPath -Value ("Start: {0}" -f (Get-Date))
Add-Content -Path $ReportPath -Value "LogDir: $LogDir"
Add-Content -Path $ReportPath -Value ""

foreach ($topo in $topologies) {
    foreach ($device in $devices) {
        foreach ($numEnv in $numEnvOptions) {
            $runTag = ("{0}_dev-{1}_env-{2}" -f ($topo -replace '[\\/]', '_'), $device, $numEnv)
            $runName = "sweep_$runTag"
            $logFile = Join-Path $LogDir ("{0}.log" -f $runName)

            $argList = @(
                '.\\main.py',
                (".\\{0}\\" -f $topo),
                '-n', $runName,
                '--device', $device,
                '--num-envs', $numEnv
            )

            Add-Content -Path $ReportPath -Value ("Run: {0}" -f $runName)
            Add-Content -Path $ReportPath -Value ("  Topology: {0}" -f $topo)
            Add-Content -Path $ReportPath -Value ("  Device: {0}" -f $device)
            Add-Content -Path $ReportPath -Value ("  NumEnv: {0}" -f $numEnv)
            Add-Content -Path $ReportPath -Value ("  Log: {0}" -f $logFile)

            $sw = [Diagnostics.Stopwatch]::StartNew()
            $exitCode = -1
            try {
                $proc = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -Wait -PassThru `
                    -RedirectStandardOutput $logFile -RedirectStandardError $logFile
                $exitCode = $proc.ExitCode
            } catch {
                Add-Content -Path $ReportPath -Value ("  ERROR: {0}" -f $_.Exception.Message)
            }
            $sw.Stop()

            $totalSec = [Math]::Round($sw.Elapsed.TotalSeconds, 3)

            $vecInit = 'n/a'
            $trainTime = 'n/a'

            $vecLine = Select-String -Path $logFile -Pattern 'VEC_ENV_INIT_SEC=' | Select-Object -Last 1
            if ($vecLine -and $vecLine.Line -match 'VEC_ENV_INIT_SEC=([0-9.]+)') {
                $vecInit = $matches[1]
            }
            $trainLine = Select-String -Path $logFile -Pattern 'TRAIN_TIME_SEC=' | Select-Object -Last 1
            if ($trainLine -and $trainLine.Line -match 'TRAIN_TIME_SEC=([0-9.]+)') {
                $trainTime = $matches[1]
            }

            Add-Content -Path $ReportPath -Value ("  ExitCode: {0}" -f $exitCode)
            Add-Content -Path $ReportPath -Value ("  WallTimeSec: {0}" -f $totalSec)
            Add-Content -Path $ReportPath -Value ("  TrainTimeSec: {0}" -f $trainTime)
            Add-Content -Path $ReportPath -Value ("  VecEnvInitSec: {0}" -f $vecInit)
            Add-Content -Path $ReportPath -Value ""
        }
    }
}

Add-Content -Path $ReportPath -Value ("End: {0}" -f (Get-Date))
Pop-Location
