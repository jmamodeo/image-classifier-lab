param([switch]$Headless, [switch]$Yes)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$action = '@ACTION@'
$release = '@RELEASE@'
$installId = '@INSTALL_ID@'
$sourceSha = '@SOURCE_SHA256@'
$uvUrl = '@UV_URL@'
$uvSha = '@UV_SHA256@'
$pythonVersion = '@PYTHON_VERSION@'

function Confirm-Checksum($Path, $Digest) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Digest) {
        throw "Checksum mismatch for $Path. The file was not used."
    }
}

function Test-Installation {
    (Test-Path -LiteralPath $python -PathType Leaf) -and
    (Test-Path -LiteralPath $launcher -PathType Leaf) -and
    (Test-Path -LiteralPath $ready -PathType Leaf) -and
    ((Get-Content -LiteralPath $ready -Raw).Trim() -eq $sourceSha)
}

function Start-Lab {
    $install = Join-Path (Join-Path $data 'installs') $installId
    $source = Join-Path $install 'source'
    $venv = Join-Path $install 'venv'
    $python = Join-Path $venv 'Scripts\python.exe'
    $launcher = Join-Path $source 'packaging\launcher.py'
    $runtime = Join-Path $data 'runtime'
    $ready = Join-Path $install 'ready'
    $lock = Join-Path $install 'setup.lock'

    if (-not (Test-Installation)) {
        New-Item -ItemType Directory -Path $install -Force | Out-Null
        try {
            New-Item -ItemType Directory -Path $lock | Out-Null
        } catch {
            throw "Cannot start setup. If no installer is running, check or remove the lock: $lock. $($_.Exception.Message)"
        }
        try {
            if (-not (Test-Installation)) {
                if (Test-Path -LiteralPath $ready) { Remove-Item -LiteralPath $ready }
                $appZip = Join-Path $PSScriptRoot 'app.zip'
                if (-not (Test-Path -LiteralPath $appZip -PathType Leaf)) {
                    throw 'app.zip is missing. Extract the entire download and keep app.zip beside the launcher.'
                }
                $uvZip = Join-Path $lock 'uv.zip'
                $uvDir = Join-Path $lock 'uv'
                Write-Host "Installing Image Classifier Lab $release. The first launch needs internet access."
                Confirm-Checksum $appZip $sourceSha
                Expand-Archive -LiteralPath $appZip -DestinationPath $source -Force
                Invoke-WebRequest -UseBasicParsing -Uri $uvUrl -OutFile $uvZip
                Confirm-Checksum $uvZip $uvSha
                Expand-Archive -LiteralPath $uvZip -DestinationPath $uvDir
                $uv = @(Get-ChildItem -LiteralPath $uvDir -Filter 'uv.exe' -File -Recurse)
                if ($uv.Count -ne 1) { throw 'Expected one uv.exe in the verified runtime archive.' }

                $uvEnv = @{
                    UV_PYTHON_INSTALL_DIR = Join-Path $data 'python'
                    UV_CACHE_DIR = Join-Path $data 'cache'
                    UV_PROJECT_ENVIRONMENT = $venv
                    TEMP = $lock
                    TMP = $lock
                }
                $previous = @{}
                try {
                    foreach ($key in $uvEnv.Keys) {
                        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
                        [Environment]::SetEnvironmentVariable($key, $uvEnv[$key])
                    }
                    & $uv[0].FullName sync --project (Join-Path $source 'packaging') `
                        --frozen --no-build --managed-python --python $pythonVersion
                    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed (exit $LASTEXITCODE)." }
                } finally {
                    foreach ($key in $previous.Keys) {
                        [Environment]::SetEnvironmentVariable($key, $previous[$key])
                    }
                }
                Push-Location -LiteralPath $source
                try {
                    & $python $launcher --check --runtime-home $runtime --hold-lock $operationOwner
                    if ($LASTEXITCODE -ne 0) { throw "The installed app could not load (exit $LASTEXITCODE)." }
                } finally {
                    Pop-Location
                }
                Set-Content -LiteralPath $ready -Value $sourceSha -Encoding Ascii
            }
        } finally {
            Remove-Item -LiteralPath $lock -Recurse -Force
        }
    }

    Write-Host "Starting Image Classifier Lab $release. Press Ctrl+C to stop."
    $launchArgs = @()
    if ($Headless) { $launchArgs = @('--headless') }
    Push-Location -LiteralPath $source
    try {
        & $python $launcher --runtime-home $runtime --hold-lock $operationOwner @launchArgs
        if ($LASTEXITCODE -ne 0) { throw "The lab exited with status $LASTEXITCODE." }
    } finally {
        Pop-Location
    }
}

function Test-ReparsePoint($Path) {
    try {
        [bool]((Get-Item -LiteralPath $Path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)
    } catch [System.Management.Automation.ItemNotFoundException] {
        $false
    }
}

function Test-EmptyLabFolder($Except) {
    foreach ($entry in Get-ChildItem -LiteralPath $data -Force) {
        if ($entry.FullName -ne $Except) { return $false }
    }
    return $true
}

function Test-LegacyInstall {
    $installs = Join-Path $data 'installs'
    if ($data -ne $defaultHome -or (Test-ReparsePoint $installs) -or
        -not (Test-Path -LiteralPath $installs -PathType Container)) { return $false }
    foreach ($prior in Get-ChildItem -LiteralPath $installs -Directory -Filter 'v*') {
        if (-not (Test-ReparsePoint $prior.FullName) -and
            (Test-Path -LiteralPath (Join-Path $prior.FullName 'source\main.py') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $prior.FullName 'source\image_classifier_lab\ui.py') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $prior.FullName 'source\packaging\launcher.py') -PathType Leaf)) {
            return $true
        }
    }
    return $false
}

function Enter-LabOperation {
    try {
        New-Item -ItemType Directory -Path $operation | Out-Null
    } catch {
        $busy = "The lab may be running. Close it before trying again. Lock: $operation"
        if (-not (Test-Path -LiteralPath $operation -PathType Container) -or
            (Test-ReparsePoint $operation)) { throw "$busy. $($_.Exception.Message)" }
        $owners = @(Get-ChildItem -LiteralPath $operation -Force)
        if ($owners.Count -ne 1 -or $owners[0].PSIsContainer -or
            (Test-ReparsePoint $owners[0].FullName) -or
            $owners[0].Name -notmatch '^[1-9][0-9]{0,8}$') { throw $busy }
        if (Get-Process -Id ([int]$owners[0].Name) -ErrorAction SilentlyContinue) { throw $busy }
        # Claim the stale file atomically. The running Python process also holds it open.
        $claim = Join-Path $operation "$PID.claim"
        try {
            [IO.File]::Move($owners[0].FullName, $claim)
        } catch {
            throw "$busy. $($_.Exception.Message)"
        }
        [IO.File]::Delete($claim)
        [IO.Directory]::Delete($operation)
        New-Item -ItemType Directory -Path $operation | Out-Null
    }
    [IO.File]::WriteAllText($operationOwner, '')
}

try {
    $architecture = $env:PROCESSOR_ARCHITEW6432
    if (-not $architecture) { $architecture = $env:PROCESSOR_ARCHITECTURE }
    if ($env:OS -ne 'Windows_NT' -or $architecture -ne '@ARCHITECTURE@') {
        throw 'This command requires 64-bit x86 Windows.'
    }

    $defaultHome = Join-Path $env:LOCALAPPDATA 'Image Classifier Lab'
    $data = $env:IMAGE_CLASSIFIER_LAB_LOCAL_HOME
    if (-not $data) { $data = $defaultHome }
    $data = [IO.Path]::GetFullPath($data).TrimEnd('\', '/')
    if ($data -eq [IO.Path]::GetPathRoot($data).TrimEnd('\', '/') -or
        $data -eq $env:USERPROFILE -or (Test-ReparsePoint $data)) {
        throw "Unsafe lab data directory: $data"
    }
    $created = $false
    if (-not (Test-Path -LiteralPath $data)) {
        if ($action -eq 'uninstall') {
            Write-Host 'Image Classifier Lab is not installed here.'
            exit 0
        }
        New-Item -ItemType Directory -Path $data | Out-Null
        $created = $true
    }

    $marker = Join-Path $data '.image-classifier-lab'
    $operation = Join-Path $data '.operation.lock'
    $operationOwner = Join-Path $operation ([string]$PID)
    Enter-LabOperation
    $prune = $false
    try {
        $managed = @('installs', 'python', 'cache', 'runtime')
        $ownership = $null
        if (-not (Test-ReparsePoint $marker)) {
            if (Test-Path -LiteralPath $marker -PathType Leaf) {
                $ownership = ([string](Get-Content -LiteralPath $marker -Raw)).Trim()
            } elseif (-not (Test-Path -LiteralPath $marker)) {
                if ($action -eq 'uninstall') {
                    $hasManaged = $false
                    foreach ($item in $managed) {
                        $path = Join-Path $data $item
                        if ((Test-Path -LiteralPath $path) -or (Test-ReparsePoint $path)) {
                            $hasManaged = $true
                            break
                        }
                    }
                    if (-not $hasManaged) {
                        Write-Host 'Image Classifier Lab is not installed here.'
                        exit 0
                    }
                }
                if (Test-EmptyLabFolder $operation) {
                    $ownership = 'existing'
                    if ($created) { $ownership = 'created' }
                } elseif (Test-LegacyInstall) {
                    $ownership = 'legacy'
                }
            }
        }
        if ($ownership -notin @('created', 'existing', 'legacy')) {
            throw "Cannot verify that Image Classifier Lab owns $data. No files were removed."
        }
        foreach ($item in $managed) {
            $path = Join-Path $data $item
            if ((Test-ReparsePoint $path) -or ((Test-Path -LiteralPath $path) -and
                -not (Test-Path -LiteralPath $path -PathType Container))) {
                throw "Unexpected item at $path. No files were removed."
            }
        }

        if ($action -eq 'uninstall') {
            Write-Host "Remove all Image Classifier Lab installs and private caches from:`n$data"
            Write-Host 'The downloaded bundle and files you saved elsewhere will be kept.'
            if (-not $Yes -and (Read-Host 'Continue? [y/N]') -notmatch '^y(es)?$') {
                Write-Host 'Cancelled.'
                exit 0
            }
            if ($ownership -eq 'legacy') {
                $installs = Join-Path $data 'installs'
                if (Test-Path -LiteralPath $installs) {
                    foreach ($prior in Get-ChildItem -LiteralPath $installs -Directory) {
                        if (Test-Path -LiteralPath (Join-Path $prior.FullName 'setup.lock')) {
                            throw 'Close the older installer before uninstalling.'
                        }
                    }
                }
            }
        }

        if (-not (Test-Path -LiteralPath $marker)) {
            Set-Content -LiteralPath $marker -Value $ownership -Encoding Ascii
        }
        if ($action -eq 'uninstall') {
            foreach ($item in $managed) {
                $path = Join-Path $data $item
                if (Test-Path -LiteralPath $path -PathType Container) {
                    # Directory.Delete does not recurse into reparse points.
                    [IO.Directory]::Delete($path, $true)
                }
            }
            [IO.File]::Delete($marker)
            $prune = $ownership -ne 'existing'
        } else {
            Start-Lab
        }
    } finally {
        [IO.File]::Delete($operationOwner)
        [IO.Directory]::Delete($operation)
        if ($prune -and (Test-EmptyLabFolder)) { [IO.Directory]::Delete($data) }
    }
    if ($action -eq 'uninstall') { Write-Host 'Image Classifier Lab was uninstalled.' }
    exit 0
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    if (-not $Headless -and -not $Yes -and [Environment]::UserInteractive) {
        Read-Host 'Press Enter to close' | Out-Null
    }
    exit 1
}
