@echo off
rem Experimental build for Ada sm_89 (RTX 4060). Same sources and flags as build.cmd, other target.
rem Run from a VS 2022 x64 developer prompt with TORCH, GGML_SRC and PACKING_SRC set (see README).
setlocal
set "NVCC_ARCH=-arch=sm_89"
set "CUDA_ARCH=89"
call "%~dp0build.cmd" || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0package-sm89.ps1" || exit /b 1
