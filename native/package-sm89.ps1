# Copy the native build to bin/win-x64-sm89 and zip it for setup.ps1 -Sm89 -BinZip.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$out = Join-Path $root "bin/win-x64-sm89"
$manifest = Get-Content -Raw (Join-Path $PSScriptRoot "build-manifest.json") | ConvertFrom-Json
$names = @($manifest.dlls.PSObject.Properties.Name)
if ($names.Count -eq 0) { throw "Empty build manifest" }
New-Item -ItemType Directory -Force -Path $out | Out-Null
foreach ($name in $names) {
    $dst = Join-Path $out $name
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $dst -Force
}
Copy-Item (Join-Path $PSScriptRoot "build-manifest.json"), (Join-Path $PSScriptRoot "SHA256SUMS") $out -Force
$cuobjdump = Get-Command cuobjdump -ErrorAction SilentlyContinue
if ($cuobjdump) {
    $elf = & $cuobjdump --list-elf (Join-Path $out "fast.dll") | Out-String
    if ($elf -notmatch "sm_89") { throw "fast.dll has no sm_89 code:`n$elf" }
}
$dist = Join-Path $root "dist"
New-Item -ItemType Directory -Force -Path $dist | Out-Null
$zip = Join-Path $dist "bin-win-x64-sm89.zip"
$items = @($names | ForEach-Object { ($_ -split '/')[0] } | Sort-Object -Unique) + @("build-manifest.json", "SHA256SUMS")
Push-Location $out
try { Compress-Archive -Path $items -DestinationPath $zip -Force } finally { Pop-Location }
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Encoding ascii "$zip.sha256" $hash
Write-Host "OK $zip"
Write-Host "SHA-256 $hash"
