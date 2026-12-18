$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$data = Join-Path $env:LOCALAPPDATA 'Image Classifier Lab'
$repoZip = 'https://github.com/jmamodeo/image-classifier-lab/archive/refs/heads/main.zip'

function Get-Python {
    foreach ($candidate in @(@('py', '-3'), @('python'), @('python3'))) {
        $exe = $candidate[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $args = @()
        if ($candidate.Count -gt 1) { $args = $candidate[1..($candidate.Count - 1)] }
        try {
            $version = & $exe @args -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
            $parts = $version.Trim().Split('.')
            if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 11)) {
                return @{ Exe = $exe; Args = $args }
            }
        } catch { }
    }
    throw 'Python 3.11 or newer is required.'
}

$python = Get-Python
New-Item -ItemType Directory -Force -Path $data | Out-Null
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("icl-" + [guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    Write-Host 'Fetching the latest Image Classifier Lab.'
    $zipPath = Join-Path $tmp 'main.zip'
    Invoke-WebRequest -Uri $repoZip -OutFile $zipPath
    Expand-Archive -LiteralPath $zipPath -DestinationPath $tmp -Force
    $src = Get-ChildItem -LiteralPath $tmp -Directory | Where-Object { $_.Name -like 'image-classifier-lab-*' } | Select-Object -First 1
    if (-not $src -or -not (Test-Path (Join-Path $src.FullName 'main.py')) -or -not (Test-Path (Join-Path $src.FullName 'requirements.txt'))) {
        throw 'The downloaded code is missing main.py or requirements.txt.'
    }
    $app = Join-Path $data 'app'
    if (Test-Path $app) { Remove-Item -LiteralPath $app -Recurse -Force }
    New-Item -ItemType Directory -Path $app | Out-Null
    Copy-Item -Path (Join-Path $src.FullName '*') -Destination $app -Recurse -Force

    $venv = Join-Path $data 'venv'
    $venvPython = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $venvPython)) {
        & $python.Exe @($python.Args) -m venv $venv
    }
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r (Join-Path $app 'requirements.txt')

    Write-Host 'Starting Image Classifier Lab. Press Ctrl+C to stop.'
    $env:IMAGE_CLASSIFIER_LAB_LOCAL_RUN = '1'
    Set-Location $app
    & $venvPython -m streamlit run main.py
} finally {
    if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
}
