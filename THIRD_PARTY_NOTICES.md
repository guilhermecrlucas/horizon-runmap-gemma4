# Third-party notices

Horizon Gemma 4 includes modified source and locally builds binary components from [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml, under the MIT license below.

* [b13077](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82) supplies the private base library and CUDA objects, including flash attention, MMQ template instances for Q4_K, Q5_1 and Q8_0, activation quantization, index handling, norm, unary and MoE reduction. The overlay in native/prefill_ggml comes from ggml/src/ggml-cuda. The files mmq.cu, mmq.cuh and mmq-load-tiles.cuh are adapted for staging and planar weights. The files mmq-vec-dot.cuh and quantize.cuh accompany them. Integration code lives in prefill_fused.cu and prefill_ggml_bridge.cu.
* [d81235049384534c167caea52b85a694f6103d14](https://github.com/ggml-org/llama.cpp/tree/d81235049384534c167caea52b85a694f6103d14) supplies ggml-base.dll for Q8_0 packing.
* The installed PyTorch Windows wheel supplies cuBLAS, cuBLASLt and the CUDA runtime for Horizon. Neither those libraries nor the optional external benchmark release and its CUDA dependencies are distributed here. Windows, the GPU driver and the Microsoft Visual C++ runtime provide system dependencies.

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Local build

The source package includes the ggml adaptations listed above. Setup builds the ggml base libraries, CUDA prefill objects and Horizon libraries on the user’s PC. The [input inventory](release.json) pins the upstream archives. The installer records the resulting library hashes in its local build manifest. The MIT notice above applies to the ggml components. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Horizon.

## Additional acknowledgments

The rotary embedding implementation credits YaRN, Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng, under the MIT license printed above.

The compatibility bridge is compiled against PyTorch 2.11.0+cu128 headers. See the complete wheel [license collection](licenses/PyTorch-LICENSE.txt) and [notices](licenses/PyTorch-NOTICE.txt). They describe the upstream wheel and its dependencies. The wheel itself is a separate installation requirement.

See [header notices](licenses/Headers.txt) for additional PyTorch, CUB, Thrust and libcudacxx credits. The [Apache license](LICENSE) and [Apache license with LLVM exceptions](licenses/STL-LLVM.txt) cover applicable header contributions, including the Microsoft C++ Standard Library under the latter terms. The Boost Software License 1.0 is reproduced in the PyTorch license collection.

The reference build uses NVIDIA CUDA Toolkit 12.8 Update 1 and the MSVC v143 toolset (compiler 19.44.35230) from Visual Studio Community 2026 with the Windows SDK 10.0.26100.0. Code generated from headers and linked runtime components may be present. NVIDIA and Microsoft retain their rights in their respective components. Their terms apply separately. The operating system, driver, standalone runtime DLLs, toolchains and model weights are excluded. Obtain the model separately under the applicable Gemma terms.

The installer retrieves [NVIDIA CUDA 12.8 Update 1 components](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json) directly from NVIDIA. Each original archive includes a LICENSE file. Review the [CUDA terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/). Python, Visual Studio, CMake and Ninja are obtained separately under their respective terms. These tools are not bundled in the source ZIP.
