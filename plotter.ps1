param(
    [Parameter(Mandatory = $true)]
    [string]$ExperimentFolder,
    [Parameter(Mandatory = $false)]
    [string]$ResultsDir
)

# Формируем путь к директории эксперимента.
if ([System.IO.Path]::IsPathRooted($ExperimentFolder)) {
    $EXPERIMENT_DIR = $ExperimentFolder
} elseif (Test-Path $ExperimentFolder) {
    $EXPERIMENT_DIR = (Resolve-Path $ExperimentFolder).Path
} else {
    $EXPERIMENT_DIR = Join-Path "data_examples" $ExperimentFolder
}

if (-not (Test-Path $EXPERIMENT_DIR)) {
    Write-Host "Directory not found: $EXPERIMENT_DIR" -ForegroundColor Red
    exit 1
}

function Resolve-RunDirectory {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ExperimentDir,
        [Parameter(Mandatory = $false)]
        [string]$RunSelector
    )

    if (-not $RunSelector) {
        $latestRun = Get-ChildItem -Path $ExperimentDir -Directory |
                     Where-Object { Test-Path (Join-Path $_.FullName "iteration0") } |
                     Sort-Object LastWriteTime -Descending |
                     Select-Object -First 1

        if (-not $latestRun) {
            Write-Host "No runs found in: $ExperimentDir" -ForegroundColor Red
            exit 1
        }
        return $latestRun.FullName
    }

    $candidates = @()
    if ([System.IO.Path]::IsPathRooted($RunSelector)) {
        $candidates += $RunSelector
    } else {
        $candidates += $RunSelector
        $candidates += Join-Path $ExperimentDir $RunSelector
        $matchingByName = Get-ChildItem -Path $ExperimentDir -Directory -ErrorAction SilentlyContinue |
                          Where-Object { $_.Name -ieq $RunSelector } |
                          Select-Object -ExpandProperty FullName
        $candidates += $matchingByName
    }

    $resolved = $candidates |
        Where-Object { $_ -and (Test-Path $_) } |
        Select-Object -First 1

    if (-not $resolved) {
        Write-Host "Results directory not found by selector '$RunSelector' in experiment '$ExperimentDir'" -ForegroundColor Red
        exit 1
    }

    if (-not (Test-Path (Join-Path $resolved "iteration0"))) {
        Write-Host "Results directory does not contain iteration0: $resolved" -ForegroundColor Red
        exit 1
    }

    return (Resolve-Path $resolved).Path
}

$LATEST_RUN = Resolve-RunDirectory -ExperimentDir $EXPERIMENT_DIR -RunSelector $ResultsDir

# Запуск plotter.py
# При необходимости замените 'python' на 'python3' или полный путь к интерпретатору.
python plotter.py `
    $EXPERIMENT_DIR `
    --results-dir $LATEST_RUN `
    --window 1 `
    --ymax 1.35
