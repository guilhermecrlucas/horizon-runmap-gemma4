# Compatibility entry point for Git users who still call the v0.1 installer.
if ($args.Count -ne 0) {
    [Console]::Error.WriteLine('Use .\setup.cmd without arguments for this version. For -Wheelhouse, -Commit or -BinZip, use the preview-v0.1 tag.')
    exit 2
}

$installer = Join-Path $PSScriptRoot 'setup.cmd'
if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
    [Console]::Error.WriteLine('Missing setup.cmd. Restore the complete source package and run .\setup.cmd.')
    exit 1
}

& $installer
exit $LASTEXITCODE
