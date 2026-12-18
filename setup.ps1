param([string]$Wheelhouse, [string]$Commit, [string]$BinZip, [switch]$Sm89)
if ($Sm89 -and !$BinZip) { throw "-Sm89 requires -BinZip with the archive from native\package-sm89.ps1" }
$ErrorActionPreference = "Stop"
if ($BinZip) { $BinZip = (Resolve-Path -LiteralPath $BinZip).ProviderPath }
Push-Location $PSScriptRoot
try {
    $release = Get-Content -Raw -LiteralPath "release.json" | ConvertFrom-Json
    $archive = $BinZip
    if (!$archive) {
        if ($release.owner -ieq 'owner' -or $release.repo -ieq 'repo') {
            throw "Set owner and repo in release.json before publishing, or use -BinZip with a local archive."
        }
        foreach ($part in @($release.owner, $release.repo, $release.tag, $release.archive)) {
            if ($part -notmatch '^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$') { throw "Invalid GitHub owner, repository, tag or archive" }
        }
        $url = "https://github.com/$($release.owner)/$($release.repo)/releases/download/$($release.tag)/$($release.archive)"
        New-Item -ItemType Directory -Force -Path .cache | Out-Null
        $archive = Join-Path $PSScriptRoot ".cache/$($release.archive)"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
    }
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    $archiveHash = $hash
    if (!$Sm89 -and $hash -ne $release.sha256) { throw "Invalid native archive SHA-256" }
    $bin = if ($Sm89) { "bin/win-x64-sm89" } else { "bin/win-x64-sm120" }
    if ($Sm89) { $env:HORIZON_BIN = (Join-Path $PSScriptRoot $bin) }
    Expand-Archive -LiteralPath $archive -DestinationPath $bin -Force
    foreach ($line in Get-Content "$bin/SHA256SUMS") {
        $hash, $name = $line -split "  ", 2
        if ((Get-FileHash -LiteralPath "$bin/$name" -Algorithm SHA256).Hash -ne $hash) { throw "Invalid DLL $name" }
    }
    Set-Content -Encoding ascii "$bin/archive.sha256" $(if ($Sm89) { $archiveHash } else { $release.sha256 })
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
