// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"

namespace gdn_recoverssm {

constexpr int32_t kMaxRows = 256;
constexpr int32_t kCachedLayers = 64;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kWindow = 4;
constexpr int32_t kMetaWidth = 4;  // page, state offset, begin, end
constexpr int32_t kPackedRows = 2 * kWindow;  // K followed by Q
constexpr int32_t kPackedElems = kPackedRows * kHeadDim;
constexpr int32_t kGateLanes = 4;  // GQA heads per token, padded
constexpr int32_t kGateGroup = kWindow * kGateLanes;
constexpr int32_t kBetaOffset = kGateGroup;
constexpr int32_t kKeyNormOffset = kBetaOffset + kGateGroup;
constexpr int32_t kQueryNormOffset = kKeyNormOffset + kWindow;
constexpr int32_t kGateElems = kKeyNormOffset + kGateGroup;
constexpr int32_t kBlockBytes = 32;
constexpr int32_t kFloatsPerBlock = kBlockBytes / sizeof(float);
constexpr int32_t kDecayOffset = 2 * kHeadDim;
constexpr int32_t kRecordGmPitch = kDecayOffset + 1;
constexpr int32_t kRecordUbPitch =
    (kRecordGmPitch + kFloatsPerBlock - 1) / kFloatsPerBlock * kFloatsPerBlock;
constexpr int32_t kHeadGmPitch = kWindow * kRecordGmPitch;
constexpr int32_t kHeadUbPitch = kWindow * kRecordUbPitch;

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

// Fixed layouts are never instantiated. Use the same C++ layout for InitBuffer and its views.
#define GDN_UB_VIEW(buffer, layout, field) \
    (buffer).GetWithOffset<std::remove_extent_t<decltype(layout::field)>>( \
        std::extent_v<decltype(layout::field)>, offsetof(layout, field))

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> AllocUb(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(count, off);
    off = (off + count * static_cast<uint32_t>(sizeof(T)) + 31u) & ~31u;
    return t;
}

__aicore__ inline AscendC::LoadData2DParams MakeLoad2D(uint8_t repeat_times, uint16_t src_stride = 1)
{
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = repeat_times;
    p.srcStride = src_stride;
    p.sid = 0;
    p.dstGap = 0;
    p.ifTranspose = false;
    return p;
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

}  // namespace gdn_recoverssm
