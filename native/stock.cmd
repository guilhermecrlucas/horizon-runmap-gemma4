@echo off
setlocal
if not defined CUDA_ARCH set "CUDA_ARCH=120"
if not defined GGML_SRC exit /b 1
cmake -S "%GGML_SRC%" -B build\stock -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% -DGGML_CUDA_DEBUG=OFF -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CUDA_NCCL=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF || exit /b 1
cmake --build build\stock --target llama ggml-cuda ggml-cpu --parallel 6 || exit /b 1
python stock.py || exit /b 1
