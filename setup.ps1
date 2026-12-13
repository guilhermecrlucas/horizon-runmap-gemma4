param([string]$Wheelhouse, [string]$Commit)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $archive = "dist/bin-win-x64-sm120.zip"
    $expected = ((Get-Content "$archive.sha256" -Raw) -split "\s+")[0]
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $expected) { throw "Invalid native archive" }
    $bin = "bin/win-x64-sm120"
    Expand-Archive -LiteralPath $archive -DestinationPath $bin -Force
    foreach ($line in Get-Content "$bin/SHA256SUMS") {
        $hash, $name = $line -split "  ", 2
        if ((Get-FileHash -LiteralPath "$bin/$name" -Algorithm SHA256).Hash -ne $hash) { throw "Invalid DLL $name" }
    }
    if (!$Commit -and (Get-Command git -ErrorAction SilentlyContinue) -and (Test-Path .git)) {
        $Commit = git rev-parse HEAD
        if ($LASTEXITCODE -or (git status --porcelain)) { throw "Use a clean clone" }
    }
    if (!$Commit) { $Commit = "UNKNOWN" }
    Set-Content -Encoding ascii "$bin/commit.txt" $Commit
    py -3.13 -m venv .venv
    if ($LASTEXITCODE) { throw "Python 3.13 x64 required" }
    $python = ".\.venv\Scripts\python.exe"
    $index = @("--extra-index-url","https://download.pytorch.org/whl/cu128")
    if ($Wheelhouse) { $index = @("--no-index","--find-links",$Wheelhouse) }
    & $python -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes -r requirements.lock @index
    if ($LASTEXITCODE) { throw "Installation failed" }
    & $python -m pip check
    if ($LASTEXITCODE) { throw "Dependency check failed" }
    & $python -c "from horizon_gemma4.paths import check_native; print(check_native())"
    if ($LASTEXITCODE) { throw "Native verification failed" }
} finally {
    Pop-Location
}
