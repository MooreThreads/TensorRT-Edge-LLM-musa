/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernels/common/argmaxKernel.h"

#include <musa_fp16.h>
#include <musa_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace
{

constexpr int32_t kRows = 4;
constexpr int32_t kSentinel = -7919;
constexpr std::array<int32_t, 7> kColumnCounts{1, 31, 32, 33, 255, 256, 257};

bool checkMusa(musaError_t status, char const* expression)
{
    if (status == musaSuccess)
    {
        return true;
    }
    std::cerr << "MUSA error in " << expression << ": " << musaGetErrorString(status) << "\n";
    return false;
}

template <typename T>
struct HostTraits;

template <>
struct HostTraits<float>
{
    static float fromFloat(float value)
    {
        return value;
    }

    static float toFloat(float value)
    {
        return value;
    }

    static char const* name()
    {
        return "float32";
    }
};

template <>
struct HostTraits<__half>
{
    static __half fromFloat(float value)
    {
        return __float2half_rn(value);
    }

    static float toFloat(__half value)
    {
        return __half2float(value);
    }

    static char const* name()
    {
        return "fp16";
    }
};

enum class Pattern
{
    kNegative,
    kTie,
    kBoundary,
};

char const* patternName(Pattern pattern)
{
    char const* name = "unknown";
    switch (pattern)
    {
    case Pattern::kNegative: name = "all-negative"; break;
    case Pattern::kTie: name = "exact-tie"; break;
    case Pattern::kBoundary: name = "numeric-boundary"; break;
    }
    return name;
}

float valueFor(Pattern pattern, int32_t row, int32_t column, int32_t columns)
{
    if (pattern == Pattern::kNegative)
    {
        int32_t const target = (row * 37 + columns / 2) % columns;
        return column == target ? -0.125F - static_cast<float>(row) * 0.03125F : -1000.0F - static_cast<float>(column);
    }
    if (pattern == Pattern::kTie)
    {
        int32_t const first = (row * 3) % columns;
        int32_t const second = columns > 1 ? (first + 1) % columns : first;
        return (column == first || column == second) ? -0.5F : -1.0F;
    }

    int32_t const target = (row * 5 + 3) % columns;
    if (column == target)
    {
        return 65504.0F;
    }
    if (column == (target + 1) % columns)
    {
        return 65503.5F;
    }
    return column % 2 == 0 ? -65504.0F : -65503.0F;
}

template <typename T>
std::vector<int32_t> cpuArgmax(std::vector<T> const& input, int32_t rows, int32_t columns)
{
    std::vector<int32_t> expected(rows);
    for (int32_t row = 0; row < rows; ++row)
    {
        float bestValue = -std::numeric_limits<float>::infinity();
        int32_t bestIndex = 0;
        for (int32_t column = 0; column < columns; ++column)
        {
            float const value = HostTraits<T>::toFloat(input[static_cast<size_t>(row) * columns + column]);
            if (value > bestValue || (value == bestValue && column < bestIndex))
            {
                bestValue = value;
                bestIndex = column;
            }
        }
        expected[row] = bestIndex;
    }
    return expected;
}

template <typename T>
bool runCase(Pattern pattern, int32_t columns, cudaStream_t stream)
{
    size_t const elementCount = static_cast<size_t>(kRows) * columns;
    std::vector<T> hostInput(elementCount);
    for (int32_t row = 0; row < kRows; ++row)
    {
        for (int32_t column = 0; column < columns; ++column)
        {
            hostInput[static_cast<size_t>(row) * columns + column]
                = HostTraits<T>::fromFloat(valueFor(pattern, row, column, columns));
        }
    }
    std::vector<int32_t> const expected = cpuArgmax(hostInput, kRows, columns);
    std::vector<int32_t> hostOutput(kRows, kSentinel);

    T* deviceInput = nullptr;
    int32_t* deviceOutput = nullptr;
    if (!checkMusa(musaMalloc(&deviceInput, elementCount * sizeof(T)), "musaMalloc(input)"))
    {
        return false;
    }
    if (!checkMusa(musaMalloc(&deviceOutput, static_cast<size_t>(kRows) * sizeof(int32_t)), "musaMalloc(output)"))
    {
        checkMusa(musaFree(deviceInput), "musaFree(input)");
        return false;
    }

    bool pass = true;
    pass = checkMusa(musaMemcpy(deviceInput, hostInput.data(), elementCount * sizeof(T), musaMemcpyHostToDevice),
               "musaMemcpy(input)")
        && pass;
    pass = checkMusa(
               musaMemcpy(deviceOutput, hostOutput.data(), hostOutput.size() * sizeof(int32_t), musaMemcpyHostToDevice),
               "musaMemcpy(output init)")
        && pass;
    trt_edgellm::kernel::invokeRowwiseArgmax<T>(deviceInput, kRows, columns, deviceOutput, stream);
    pass = checkMusa(musaPeekAtLastError(), "invokeRowwiseArgmax launch") && pass;
    pass = checkMusa(musaStreamSynchronize(stream), "musaStreamSynchronize") && pass;
    pass = checkMusa(
               musaMemcpy(hostOutput.data(), deviceOutput, hostOutput.size() * sizeof(int32_t), musaMemcpyDeviceToHost),
               "musaMemcpy(output)")
        && pass;

    for (int32_t row = 0; row < kRows; ++row)
    {
        if (hostOutput[row] != expected[row])
        {
            std::cerr << "MISMATCH dtype=" << HostTraits<T>::name() << " pattern=" << patternName(pattern)
                      << " rows=" << kRows << " cols=" << columns << " row=" << row << " expected=" << expected[row]
                      << " actual=" << hostOutput[row] << "\n";
            pass = false;
        }
    }

    pass = checkMusa(musaFree(deviceOutput), "musaFree(output)") && pass;
    pass = checkMusa(musaFree(deviceInput), "musaFree(input)") && pass;
    if (pass)
    {
        std::cout << "PASS dtype=" << HostTraits<T>::name() << " pattern=" << patternName(pattern) << " rows=" << kRows
                  << " cols=" << columns << "\n";
    }
    return pass;
}

bool runInvalidDimensionGuards(cudaStream_t stream)
{
    int32_t* deviceOutput = nullptr;
    if (!checkMusa(musaMalloc(&deviceOutput, sizeof(int32_t)), "musaMalloc(guard output)"))
    {
        return false;
    }

    bool pass = true;
    std::array<int32_t, 2> const invalidRows{0, 3};
    std::array<int32_t, 2> const invalidColumns{7, 0};
    for (size_t i = 0; i < invalidRows.size(); ++i)
    {
        int32_t const sentinel = kSentinel - static_cast<int32_t>(i);
        int32_t hostOutput = sentinel;
        pass = checkMusa(musaMemcpy(deviceOutput, &hostOutput, sizeof(hostOutput), musaMemcpyHostToDevice),
                   "musaMemcpy(guard init)")
            && pass;
        trt_edgellm::kernel::invokeRowwiseArgmax<float>(
            nullptr, invalidRows[i], invalidColumns[i], deviceOutput, stream);
        pass = checkMusa(musaPeekAtLastError(), "invalid-dimension launch") && pass;
        pass = checkMusa(musaStreamSynchronize(stream), "invalid-dimension synchronize") && pass;
        pass = checkMusa(musaMemcpy(&hostOutput, deviceOutput, sizeof(hostOutput), musaMemcpyDeviceToHost),
                   "musaMemcpy(guard output)")
            && pass;
        if (hostOutput != sentinel)
        {
            std::cerr << "GUARD MISMATCH rows=" << invalidRows[i] << " cols=" << invalidColumns[i]
                      << " expected_sentinel=" << sentinel << " actual=" << hostOutput << "\n";
            pass = false;
        }
        else
        {
            std::cout << "PASS guard rows=" << invalidRows[i] << " cols=" << invalidColumns[i]
                      << " sentinel_unchanged\n";
        }
    }

    trt_edgellm::kernel::invokeRowwiseArgmax<__half>(nullptr, 0, 0, nullptr, stream);
    pass = checkMusa(musaPeekAtLastError(), "null invalid-dimension launch") && pass;
    pass = checkMusa(musaStreamSynchronize(stream), "null invalid-dimension synchronize") && pass;
    if (pass)
    {
        std::cout << "PASS guard rows=0 cols=0 null_io_noop\n";
    }
    pass = checkMusa(musaFree(deviceOutput), "musaFree(guard output)") && pass;
    return pass;
}

bool printDeviceInfo()
{
    int deviceCount = 0;
    if (!checkMusa(musaGetDeviceCount(&deviceCount), "musaGetDeviceCount"))
    {
        return false;
    }
    int currentDevice = -1;
    if (!checkMusa(musaGetDevice(&currentDevice), "musaGetDevice"))
    {
        return false;
    }
    musaDeviceProp properties{};
    if (!checkMusa(musaGetDeviceProperties(&properties, currentDevice), "musaGetDeviceProperties"))
    {
        return false;
    }
    char const* visibleDevices = std::getenv("MTHREADS_VISIBLE_DEVICES");
    std::cout << "DEVICE logical=" << currentDevice
              << " visible=" << (visibleDevices != nullptr ? visibleDevices : "<unset>") << " count=" << deviceCount
              << " name=" << properties.name << " capability=" << properties.major << "." << properties.minor << "\n";
    return true;
}

} // namespace

int main()
{
    if (!printDeviceInfo())
    {
        return EXIT_FAILURE;
    }

    cudaStream_t stream = nullptr;
    if (!checkMusa(musaStreamCreate(&stream), "musaStreamCreate"))
    {
        return EXIT_FAILURE;
    }

    bool pass = runInvalidDimensionGuards(stream);
    for (int32_t columns : kColumnCounts)
    {
        for (Pattern pattern : {Pattern::kNegative, Pattern::kTie, Pattern::kBoundary})
        {
            pass = runCase<float>(pattern, columns, stream) && pass;
            pass = runCase<__half>(pattern, columns, stream) && pass;
        }
    }

    pass = checkMusa(musaStreamDestroy(stream), "musaStreamDestroy") && pass;
    std::cout << (pass ? "SUMMARY PASS cases=42 guards=3\n" : "SUMMARY FAIL\n");
    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
