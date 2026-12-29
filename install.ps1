# ScarabHive: install into .venv, give this installation its own signing key and its admin a password of its own,
# start the API, open the browser.
#   powershell -ExecutionPolicy Bypass -File install.ps1
# Running it again installs what a git pull added and starts the API (stop a running one first).
# INSTALLATION.md has the steps by hand.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Checked([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $arguments" }
}

function Test-Python([string]$exe, [string[]]$prefix) {
    $ErrorActionPreference = "Continue"  # with "Stop", a mere warning on stderr throws: a healthy .venv would be removed
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { return $false }
    # not newer than 3.14 (requires-python in pyproject.toml): some packages (onnxruntime) have no build for 3.15 yet
    try { & $exe @prefix -c "import sys; sys.exit(not (3, 12) <= sys.version_info < (3, 15))" *> $null } catch { return $false }
    return $LASTEXITCODE -eq 0
}

$bin = Join-Path $PSScriptRoot ".venv\Scripts"
$python = Join-Path $bin "python.exe"
# A .venv of an earlier run with a Python outside that range: made again, it holds nothing but the installation.
if ((Test-Path $python) -and -not (Test-Python $python @())) {
    Write-Host ".venv has a Python that is not 3.12 to 3.14: making it again."
    Remove-Item -Recurse -Force .venv
}
if (-not (Test-Path .venv)) {
    # The py launcher first: "python" may be the Microsoft Store's stand-in. Each version by name: "py -3" is the newest.
    $pyExe = $null
    $pyPrefix = @()
    foreach ($version in "-3.14", "-3.13", "-3.12") {
        if (Test-Python "py" @($version)) { $pyExe = "py"; $pyPrefix = @($version); break }
    }
    if (-not $pyExe -and (Test-Python "python" @())) { $pyExe = "python" }
    if (-not $pyExe) {
        Write-Host "Python 3.12 to 3.14 is needed: https://www.python.org/downloads/" -ForegroundColor Red
        exit 1
    }
    Invoke-Checked $pyExe ($pyPrefix + @("-m", "venv", ".venv"))
}
if (-not (Test-Path $python)) {
    Write-Host ".venv holds no Python: remove the folder and run this again." -ForegroundColor Red
    exit 1
}

Invoke-Checked $python @("-m", "pip", "install", "-U", "pip")
# requirements/lock.txt: the version of every package. Not beside further plugin roots (private.txt): those are
# resolved together with the core and bring their own versions, which this lock would undo.
$lock = @("-c", "requirements/lock.txt")
if (Test-Path requirements/private.txt) { $lock = @() }
Invoke-Checked $python (@("-m", "pip", "install", "-e", ".") + $lock)

# requirements/optional.txt: what may fail without failing the install (today reportlab's cairo
# backend, which draws SVG layers in images; on Windows pycairo comes as a wheel).
& $python -m pip install -r requirements/optional.txt @lock
$svgOff = $LASTEXITCODE -ne 0
if ($svgOff) {
    Write-Host "Going on without SVG layers in images (requirements/optional.txt, see above). To add them: run install.ps1 again." -ForegroundColor Yellow
}

& $python -m agent_system.config.local_layer signing-key
if ($LASTEXITCODE -ne 0) { Write-Host "Going on: the Setup panel shows the signing key." -ForegroundColor Yellow }
# Not past a failed or aborted step: an admin of an older install may still open with admin123.
& $python -m agent_system.auth.first_admin
if ($LASTEXITCODE -ne 0) {
    Write-Host "The admin password was not set (see above), so the API is not started. Run this script again." -ForegroundColor Red
    exit 1
}

$port = if ($env:PORT) { $env:PORT } else { "8000" }
$url = "http://127.0.0.1:$port"
Write-Host ""
Write-Host "Starting ScarabHive at $url -- the browser opens when it answers."
if ($svgOff) { Write-Host "SVG layers in images are off: run install.ps1 again." -ForegroundColor Yellow }
Write-Host ""

# How to log in, once the API answers: printed now, its start-up lines would push it off the screen.
$waiter = Start-Process -PassThru -NoNewWindow -FilePath $python -ArgumentList "scripts\when_it_answers.py", $url, ".venv\Scripts\agent-api.exe", "--open"
$null = $waiter.Handle  # held, so that HasExited speaks of this process and not of a later one with its number
try { & (Join-Path $bin "agent-api.exe") }
finally { if (-not $waiter.HasExited) { $waiter.Kill() } }  # an API that did not start: nothing left to wait for
