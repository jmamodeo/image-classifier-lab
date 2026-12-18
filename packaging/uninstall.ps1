param([switch]$Yes)
$ErrorActionPreference = 'Stop'

$data = Join-Path $env:LOCALAPPDATA 'Image Classifier Lab'
if (-not (Test-Path $data)) {
    Write-Host 'Image Classifier Lab is not installed here.'
    exit 0
}

Write-Host 'Remove the local Image Classifier Lab, its virtual environment, and its downloaded code from:'
Write-Host $data
if (-not $Yes) {
    $response = Read-Host 'Continue? [y/N]'
    if ($response -notmatch '^(y|yes)$') {
        Write-Host 'Cancelled.'
        exit 0
    }
}

Remove-Item -LiteralPath $data -Recurse -Force
Write-Host 'Image Classifier Lab was uninstalled.'
