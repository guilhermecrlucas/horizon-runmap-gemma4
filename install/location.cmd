@echo off
rem Stable sibling directory. Hash the full source location, not its contents.
set "HR_ID="
set "HR_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if defined PROCESSOR_ARCHITEW6432 set "HR_PS=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
for /f "delims=" %%K in ('%HR_PS% -NoProfile -NonInteractive -Command "[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes([Environment]::CurrentDirectory.ToUpperInvariant()))).Replace('-','').Substring(0,16)"') do set "HR_ID=%%K"
if not defined HR_ID exit /b 1
for %%P in ("..") do set "HR=%%~fP\.hr-%HR_ID%"
if not "%HR:~99,1%"=="" set "HR=%LOCALAPPDATA%\.hr-%HR_ID%"
exit /b 0
