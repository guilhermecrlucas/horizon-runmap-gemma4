@echo off
setlocal
if not defined NVCC_ARCH set "NVCC_ARCH=-arch=sm_120"
set "LINK=/PDBALTPATH:release.pdb"
cd /d "%~dp0"
if not defined TORCH exit /b 1
for %%D in (decode context planar pipeline packed) do if not exist %%D mkdir %%D
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o unpack.dll unpack.cu || exit /b 1
cl /nologo /O2 /EHsc /MD /LD /std:c++17 planar_dxgi.cpp /Fe:dxgi-memory-v2.dll /link dxgi.lib || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o fast.dll fast.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/cache.dll device_cache.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/graph.dll graph_graph.cu attention.cu graph_overlap.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -I . -o planar/down.dll planar_down.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -I . -o planar/projection.dll planar_projection.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o fusions-tuned.dll graph_fusions.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/shared.dll decode_shared.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/attention.dll decode_attention.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/norm.dll decode_norm.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o context/attention.dll context_attention.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decoding.dll history_decoding.cu || exit /b 1
cl /nologo /O2 /EHsc /MD /LD /std:c++17 packed_arena.cpp /Fe:packed\arena.dll || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o context/arena.dll context_arena.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/prefill.dll decode_prefill.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/dma.dll decode_dma.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o decode/handoff.dll decode_handoff.cu || exit /b 1
nvcc --shared --cudart shared -std=c++17 %NVCC_ARCH% -o packed/packed.dll packed_prefill.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o pipeline/handoff.dll pipeline_handoff.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o pipeline/resident.dll pipeline_resident.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o pipeline/shortarena.dll pipeline_shortarena.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o pipeline/pipeline.dll pipeline_pipeline.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o pipeline/guarded.dll pipeline_guarded.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -I . -o planar/resident.dll planar_resident.cu || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -I . -o planar/guarded.dll planar_guarded.cu || exit /b 1
cl /nologo /O2 /EHsc /MD /LD /std:c++17 /bigobj /DNOMINMAX /DPREFILL_LAST /DPREFILL_COMPAT=2048 /I"%TORCH%\include" /I"%CUDA_PATH%\include" prefill_native.cpp /Fe:prefill-compat.dll /link /LIBPATH:"%TORCH%\lib" torch_cpu.lib c10.lib "%CUDA_PATH%\lib\x64\cudart.lib" || exit /b 1
cl /nologo /O2 /EHsc /MD /LD /std:c++17 /I"%CUDA_PATH%\include" prefill_blas.cpp /Fe:blas-gemm.dll /link "%CUDA_PATH%\lib\x64\cublas.lib" || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -I . -o planar/blas.dll matrix_blas.cu -lcublas || exit /b 1
nvcc --shared --cudart shared --fmad=false -std=c++17 %NVCC_ARCH% -o context/probe.dll context_probe.cu || exit /b 1
copy /b packed\arena.dll workspace.dll || exit /b 1
call legacy-base.cmd || exit /b 1
call stock.cmd || exit /b 1
