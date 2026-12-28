@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
pushd "%~dp0" || exit /b 1
call install\location.cmd
if errorlevel 1 goto access
if not exist "%HR%\" mkdir "%HR%"
if not exist "%HR%\" goto access
echo Horizon for Windows - first installation can take several minutes.
echo Allow 15 GiB of free space. First download about 3.61 GB plus any missing Microsoft tools.
echo Private installation and logs in "%HR%"
if exist "%HR%\STOP" exit /b 130
if exist "%~dp0..\STOP" exit /b 130
if exist "%~dp0STOP" exit /b 130
"%HR_PS%" -NoProfile -Command ^
 "$ErrorActionPreference='Stop'; $base=$env:HR; $log=Join-Path $base 'bootstrap.log'; try {" ^
 "if([Environment]::OSVersion.Version.Build -lt 22000 -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64'){throw 'Windows 11 x64 is required.'};" ^
 "$private=Join-Path $base 'python-3.13.17'; $py=Join-Path $private 'tools\python.exe';" ^
 "if(![IO.File]::Exists($py)) { $tmp=Join-Path $base ([guid]::NewGuid().ToString('N')); $pkg=$tmp+'.zip';" ^
 "Write-Host 'Preparing private Python 3.13 x64 from NuGet (15 MB). No system changes.'; Add-Content -LiteralPath $log -Value 'Python bootstrap from NuGet 3.13.17';" ^
 "$url='https://api.nuget.org/v3-flatcontainer/python/3.13.17/python.3.13.17.nupkg';" ^
 "$req=[Net.HttpWebRequest]::Create($url); $req.AllowAutoRedirect=$false; $req.Timeout=45000; $r=$req.GetResponse(); if($r.ContentLength -ne 14826465){throw 'Wrong Python package size'};" ^
 "$f=[IO.File]::OpenWrite($pkg); try {$r.GetResponseStream().CopyTo($f)} finally {$f.Dispose();$r.Dispose()};" ^
 "if((Get-FileHash -LiteralPath $pkg -Algorithm SHA256).Hash -ne 'DCE409744B088F94C6E37BA41F8100C384C27E029E843237364C602D30D475E5'){throw 'Python checksum mismatch'};" ^
 "Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::ExtractToDirectory($pkg,$tmp);" ^
 "$sig=Get-AuthenticodeSignature -LiteralPath (Join-Path $tmp 'tools\python.exe'); if($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notlike 'CN=Python Software Foundation,*'){throw 'Untrusted Python signature'};" ^
 "[IO.Directory]::Move($tmp,$private) };" ^
 "if((Get-FileHash -LiteralPath $py -Algorithm SHA256).Hash -ne '7C2FC2B303A4EE3CC14CC17B47BC6E8BCA98C78792EDD123B846A560DA44B203'){throw 'Private Python changed. Extract a trusted fresh copy of Horizon.'};" ^
 "& $py -I -B -u -X utf8 install\setup.py; exit $LASTEXITCODE" ^
 "} catch {Add-Content -LiteralPath $log -Value $_.Exception.Message; Write-Host $_.Exception.Message; Write-Host 'Check internet access and folder permissions, then run .\setup.cmd again. Log:' $log; exit 1}"
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
:access
echo Cannot prepare the private folder. Check write access and Windows PowerShell, then run .\setup.cmd again.
popd
exit /b 1
