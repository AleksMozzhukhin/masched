param(
    [Parameter(Mandatory = $true)]
    [string]$ExperimentFolder
)

# Формируем путь к директории эксперимента
$EXPERIMENT_DIR = Join-Path "data_examples" $ExperimentFolder

if (-not (Test-Path $EXPERIMENT_DIR)) {
    Write-Host "Directory not found: $EXPERIMENT_DIR" -ForegroundColor Red
    exit 1
}

# Находим последний (по времени модификации) подкаталог/файл
$LATEST_RUN = Get-ChildItem -Path $EXPERIMENT_DIR |
              Sort-Object LastWriteTime -Descending |
              Select-Object -First 1

if (-not $LATEST_RUN) {
    Write-Host "No runs found in: $EXPERIMENT_DIR" -ForegroundColor Red
    exit 1
}

# Запуск plotter.py
# При необходимости замените 'python' на 'python3' или полный путь к интерпретатору.
python plotter.py `
    $EXPERIMENT_DIR `
    --results-dir $LATEST_RUN.FullName `
    --window 1 `
    --ymax 25.0
