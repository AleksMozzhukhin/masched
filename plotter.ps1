param(
    [Parameter(Mandatory = $true)]
    [string]$ExperimentFolder,
    [Parameter(Mandatory = $false)]
    [string]$ResultsDir
)

# Формируем путь к директории эксперимента
if ([System.IO.Path]::IsPathRooted($ExperimentFolder)) {
    $EXPERIMENT_DIR = $ExperimentFolder
} else {
    $EXPERIMENT_DIR = Join-Path "data_examples" $ExperimentFolder
}

if (-not (Test-Path $EXPERIMENT_DIR)) {
    Write-Host "Directory not found: $EXPERIMENT_DIR" -ForegroundColor Red
    exit 1
}

# Находим последний (по времени модификации) подкаталог/файл
if ($ResultsDir) {
    if ([System.IO.Path]::IsPathRooted($ResultsDir)) {
        $LATEST_RUN = $ResultsDir
    } else {
        $LATEST_RUN = Join-Path $EXPERIMENT_DIR $ResultsDir
    }
    if (-not (Test-Path $LATEST_RUN)) {
        Write-Host "Results directory not found: $LATEST_RUN" -ForegroundColor Red
        exit 1
    }
    if (-not (Test-Path (Join-Path $LATEST_RUN "iteration0"))) {
        Write-Host "Results directory does not contain iteration0: $LATEST_RUN" -ForegroundColor Red
        exit 1
    }
} else {
    $LATEST_RUN = Get-ChildItem -Path $EXPERIMENT_DIR -Directory |
                  Where-Object { Test-Path (Join-Path $_.FullName "iteration0") } |
                  Sort-Object LastWriteTime -Descending |
                  Select-Object -First 1

    if (-not $LATEST_RUN) {
        Write-Host "No runs found in: $EXPERIMENT_DIR" -ForegroundColor Red
        exit 1
    }
    $LATEST_RUN = $LATEST_RUN.FullName
}

# Запуск plotter.py
# При необходимости замените 'python' на 'python3' или полный путь к интерпретатору.
python plotter.py `
    $EXPERIMENT_DIR `
    --results-dir $LATEST_RUN `
    --window 1 `
    --ymax 20.0
