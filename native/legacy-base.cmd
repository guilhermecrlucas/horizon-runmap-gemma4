@echo off
setlocal
if not defined CUDA_ARCH set "CUDA_ARCH=120"
if not defined PACKING_SRC exit /b 1
cmake -S "%PACKING_SRC%" -B build\packing -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DGGML_NATIVE=OFF || exit /b 1
cmake --build build\packing --target ggml-base || exit /b 1
copy /b build\packing\bin\ggml-base.dll ggml-base.dll || exit /b 1
