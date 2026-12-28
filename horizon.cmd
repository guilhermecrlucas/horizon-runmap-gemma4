@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call install\location.cmd
if errorlevel 1 goto missing
if not exist "%HR%\active" goto missing
set "HR_ENV="
set "HR_APP="
for /f "tokens=1,2" %%A in ('%SystemRoot%\System32\findstr.exe /r /x /c:"e[0-9a-f]* n[0-9a-f]*" "%HR%\active"') do (
 set "HR_ENV=%%A"
 set "HR_APP=%%B"
)
if not defined HR_APP goto missing
if not exist "%HR%\%HR_ENV%\Scripts\python.exe" goto missing
"%HR%\%HR_ENV%\Scripts\python.exe" -I -B -X utf8 install\start.py %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
:missing
echo The program needs setup or repair. Run .\setup.cmd
popd
exit /b 1
