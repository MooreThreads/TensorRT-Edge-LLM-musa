<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# MUSA rowwise argmax evidence

This slice adapts only `cpp/kernels/common/argmaxKernel.{cu,h}`. The direct harness calls
`trt_edgellm::kernel::invokeRowwiseArgmax` for both explicit instantiations; it does not
provide a replacement test kernel or a CPU fallback.

The source commit is `bb291453bc10d9bd1142070c605e090d4e483ee2` (the requested base). The
allocated image is `MUSA 5.3.0 container`, based on
`<MUSA_5.3.0_BASE_IMAGE>`.

```text
$ git rev-parse HEAD
bb291453bc10d9bd1142070c605e090d4e483ee2
```

## Toolchain and device

Exact discovery commands:

```text
$ /usr/local/musa/bin/mcc --version
clang version 14.0.0 (mtcc)
mcc version 5.3.0
Target: x86_64-unknown-linux-gnu

$ /usr/local/musa/bin/musaInfo
device# 0 (logical; MTHREADS_VISIBLE_DEVICES=2)
Name: MTT S5000
Driver Version: 5.3
Runtime Version: 5.2
compute capability: 3.1
warpSize: 32
```

The assigned physical GPU index was 2; MUSA exposed it as logical device 0. The test used
`OMP_NUM_THREADS=2` and `MTHREADS_VISIBLE_DEVICES=2`.

## Build and run

These are the exact commands used from the repository root. MCC native MUSA mode is used
because the installed CUDA-to-MUSA wrapper rejects `mp_31`; both objects are still built
from the production `.cu` source and linked into one MUSA executable.

```bash
export MUSA_HOME=/usr/local/musa
export PATH=/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH
export MTHREADS_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=2
mkdir -p build-musa-argmax
/usr/local/musa/bin/mcc -x musa -mtgpu -std=c++17 --offload-arch=mp_31 -I$PWD/cpp -c $PWD/cpp/kernels/common/argmaxKernel.cu -o $PWD/build-musa-argmax/argmaxKernel.o
/usr/local/musa/bin/mcc -x musa -mtgpu -std=c++17 --offload-arch=mp_31 -I$PWD/cpp -c $PWD/tests/musa/argmaxKernelMusaTest.cu -o $PWD/build-musa-argmax/argmaxKernelMusaTest.o
/usr/local/musa/bin/mcc -mtgpu --offload-arch=mp_31 $PWD/build-musa-argmax/argmaxKernel.o $PWD/build-musa-argmax/argmaxKernelMusaTest.o -L/usr/local/musa/lib -lmusart -o $PWD/build-musa-argmax/argmaxKernelMusaTest
$PWD/build-musa-argmax/argmaxKernelMusaTest
```

Runtime output began with:

```text
DEVICE logical=0 visible=2 count=1 name=MTT S5000 capability=3.1
```

The independent host oracle converts each input element to `float`, scans each row in
column order, and retains the lower index on exact equality. Four rows were run for every
combination of dtype (`float32`, `fp16`), pattern (`all-negative`, `exact-tie`,
`numeric-boundary`), and column count (`1, 31, 32, 33, 255, 256, 257`): 42 cases total.
The non-block tails are 33, 255, and 257; the exact-tie pattern is all-negative and checks
the lower-index policy. Input and output allocations were checked before every case.

Guard results and final summary:

```text
PASS guard rows=0 cols=7 sentinel_unchanged
PASS guard rows=3 cols=0 sentinel_unchanged
PASS guard rows=0 cols=0 null_io_noop
SUMMARY PASS cases=42 guards=3
```

There were no mismatch lines, allocation errors, launch errors, or synchronization errors.

## Explicitly excluded

This evidence does not cover TensorRT, model loading, ONNX export, attention/GEMM kernels,
the full Edge LLM pipeline, or CUDA-device execution. It establishes only the common
rowwise argmax launcher on the allocated MUSA device; no CPU fallback is used for success.
