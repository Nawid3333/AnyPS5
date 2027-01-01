#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DccMetadata.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::DccKeys;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::StorageTexture;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 32;
constexpr std::uint32_t Side = 128;
constexpr std::uint32_t Format8888Unorm = 56;
constexpr std::uint32_t TileRenderTarget64KB = 0x1b;
constexpr std::uint32_t Type2D = 9;
constexpr std::uint32_t Type2DArray = 13;
constexpr std::size_t SurfaceBytes = 65536;
constexpr std::size_t KeyBytes = SurfaceBytes / 256;
constexpr std::size_t KeysOffset = SurfaceBytes;
constexpr std::size_t SampleTexelBytes = 4;
constexpr std::size_t UnalignedBlockBytes = 2 * 65536 + 2048;
constexpr std::size_t ArenaBytes = 3 * 65536;

alignas(256) constexpr std::array<std::uint32_t, 8> WriteRowCode{
    0x7e020281, 0x7e0402f2, 0x7e0602f2, 0x7e0802f2, 0x7e0a02f2, 0xf0201f08, 0x00010200, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 11> SampleSecondTexelCode{
    0x34060084, 0x7e2802ff, 0x3c400000, 0x7e2a02ff, 0x3b800000, 0xf09c0f08, 0x00610a14, 0xbf8c3f70,
    0xe0781000, 0x80000a03, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 8> WriteFirstRowCode{
    0x7e020280, 0x7e0402f2, 0x7e0602f2, 0x7e0802f2, 0x7e0a02f2, 0xf0201f08, 0x00010200, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 6> ClearKeysCode{
    0x34020083, 0x7e040280, 0x7e060280, 0xe0741000, 0x80000201, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 9> WriteFirstRowOfLayersCode{
    0x7e020280, 0x7e040280, 0x7e0602f2, 0x7e0802f2, 0x7e0a02f2, 0x7e0c02f2, 0xf0201f28, 0x00010300, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 6> ReadFirstRowOfLayersCode{
    0x7e020280, 0x7e040280, 0xf0001f28, 0x00010300, 0xbf8c3f70, 0xbf810000,
};

constexpr std::array<std::uint32_t, 4> PointSampler{0x00000092u, 0x00fff000u, 0u, 0u};

std::uint64_t AddressOf(const void* data) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
}

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(ArenaBytes, 65536));
        if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, ArenaBytes, PAGE_READWRITE, ArenaBytes);
#else
        constexpr std::uintptr_t alignment = 65536;
        void* mapped = mmap(nullptr, ArenaBytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            const auto begin = reinterpret_cast<std::uintptr_t>(mapped);
            const auto aligned = (begin + alignment - 1) & ~(alignment - 1);
            if (aligned != begin) munmap(mapped, aligned - begin);
            if (aligned + ArenaBytes != begin + ArenaBytes + alignment) munmap(reinterpret_cast<void*>(aligned + ArenaBytes), begin + alignment - aligned);
            block = reinterpret_cast<std::uint8_t*>(aligned);
            GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, ArenaBytes);
        }
#endif
        Require(block != nullptr, "staged clear sampled read: cannot allocate the guest block");
        Require(AgcDriver::GuestMemory::Watched(AddressOf(block), UnalignedBlockBytes), "staged clear sampled read: the guest block is not write-watched");
        GuestAllocations::Mutation().Add(block, UnalignedBlockBytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(block, ArenaBytes);
        GuestArena::GuestArenaRelease_nid_postfix(block, ArenaBytes);
#else
        munmap(block, ArenaBytes);
        GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(block, ArenaBytes);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() { return block; }

private:
    std::uint8_t* block = nullptr;
};

std::array<std::uint32_t, 8> TextureDescriptor(const std::uint8_t* texels, const std::uint8_t* keys, std::uint32_t layers = 1) {
    const auto address = AddressOf(texels);
    const auto meta = AddressOf(keys) >> 8u;
    return {
        static_cast<std::uint32_t>(address >> 8u),
        static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Format8888Unorm << 20u) | (((Side - 1u) & 3u) << 30u),
        ((Side - 1u) >> 2u) | ((Side - 1u) << 14u),
        0xfacu | (TileRenderTarget64KB << 20u) | ((layers > 1u ? Type2DArray : Type2D) << 28u),
        layers - 1u,
        0u,
        (1u << 20u) | (1u << 21u) | (static_cast<std::uint32_t>(meta & 0xffu) << 24u),
        static_cast<std::uint32_t>(meta >> 8u),
    };
}

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = AddressOf(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

void Dispatch(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData, bool finish = true) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0u, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    const auto result = ShaderRecompiler::Recompile(request);
    device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
    if (finish) device.WaitIdle();
}

std::size_t Count(const std::uint8_t* bytes, std::size_t size, std::uint8_t value) {
    return static_cast<std::size_t>(std::count(bytes, bytes + size, value));
}

struct Surface {
    std::uint8_t* texels;
    std::uint8_t* keys;
    std::array<std::uint32_t, 8> texture;
};

Surface PrepareSurface(std::uint8_t* block) {
    auto* texels = block;
    auto* keys = texels + KeysOffset;
    std::memset(texels, 0x55, SurfaceBytes);
    std::memset(keys, 0xff, KeyBytes);
    AgcDriver::GuestMemory::BumpCollectEpoch();
    return {texels, keys, TextureDescriptor(texels, keys)};
}

void WriteFirstRow(AgcDriver::VulkanDevice& device, const Surface& surface, bool finish) {
    std::vector<std::uint32_t> writeData(16, 0u);
    std::copy(surface.texture.begin(), surface.texture.end(), writeData.begin() + 4);
    Dispatch(device, WriteFirstRowCode, writeData, finish);
}

void ClearKeys(AgcDriver::VulkanDevice& device, const Surface& surface, bool finish) {
    static_assert(KeyBytes == Threads * 8u);
    std::vector<std::uint32_t> clearData(16, 0u);
    const auto keys = BufferDescriptor(surface.keys, KeyBytes);
    std::copy(keys.begin(), keys.end(), clearData.begin());
    Dispatch(device, ClearKeysCode, clearData, finish);
}

bool SubmitAndFinish(std::uint64_t address, std::size_t bytes) {
    auto* const recorder = AgcDriver::Graphics::Recorder::Active();
    if (recorder == nullptr) return false;
    recorder->Submit();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!recorder->FinishedWriteOverlaps(address, bytes)) {
        if (!recorder->PendingWriteOverlaps(address, bytes)) return false;
        Require(std::chrono::steady_clock::now() < deadline, "the submitted kernel never finished");
        std::this_thread::yield();
    }
    return true;
}

bool FillKeyBytes(AgcDriver::VulkanDevice& device, std::uint8_t* keys, std::size_t bytes, std::uint32_t key) {
    const auto word = key * 0x01010101u;
    if (!device.FillBuffer(AddressOf(keys), bytes, std::array<std::uint32_t, 4>{word, word, word, word})) return false;
    StorageTexture::NoteKeysFill(AddressOf(keys), bytes, static_cast<std::uint8_t>(key));
    return true;
}

bool FillKeys(AgcDriver::VulkanDevice& device, const Surface& surface, std::uint32_t key, bool finish) {
    if (finish) device.WaitIdle();
    return FillKeyBytes(device, surface.keys, KeyBytes, key);
}

void RequireSampled(AgcDriver::VulkanDevice& device, const Surface& surface, std::uint32_t expected, const char* what) {
    std::vector<std::uint32_t> userData(24, 0u);
    std::vector<std::uint32_t> outputData(Threads * 4u, 0xdeadbeefu);
    const auto results = BufferDescriptor(outputData.data(), Threads * 16u);
    std::copy(results.begin(), results.end(), userData.begin());
    std::copy(surface.texture.begin(), surface.texture.end(), userData.begin() + 4);
    std::copy(PointSampler.begin(), PointSampler.end(), userData.begin() + 12);
    Dispatch(device, SampleSecondTexelCode, userData);
    for (std::uint32_t index = 0; index < Threads * 4u; ++index) {
        char message[320];
        std::snprintf(message, sizeof(message), "%s: component %u of thread %u is 0x%08x, expected 0x%08x", what, index % 4u, index / 4u, outputData[index], expected);
        Require(outputData[index] == expected, message);
    }
}

void StoreKeys(std::uint8_t* keys, int key) {
    std::memset(keys, key, KeyBytes);
    AgcDriver::GuestMemory::BumpCollectEpoch();
}

void FillTexels(StorageTexture& image, std::uint32_t layer) {
    const char* refusal = nullptr;
    constexpr std::uint32_t White = 0xffffffffu;
    Require(image.FillClear(std::array<std::uint32_t, 4>{White, White, White, White}, layer, refusal), "the image refused the fill of its texels");
}

void RunLayerClears(AgcDriver::VulkanDevice& device, std::uint8_t* block) {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    constexpr std::uint32_t Layers = 2;
    auto* const keys = block + Layers * SurfaceBytes;
    const Surface layer{block, keys, TextureDescriptor(block, keys)};
    const auto whole = TextureDescriptor(block, keys, Layers);
    std::vector<std::uint32_t> userData(16, 0u);
    std::copy(whole.begin(), whole.end(), userData.begin() + 4);
    enum class KeyWriter { None, RecordedFill, FinishedKernel };
    const auto writeBothLayers = [&](int firstLayerKey, KeyWriter writer = KeyWriter::None) {
        std::memset(block, 0x55, SurfaceBytes);
        std::memset(block + SurfaceBytes, 0xff, SurfaceBytes);
        std::memset(keys, 0xff, Layers * KeyBytes);
        std::memset(keys, firstLayerKey, KeyBytes);
        AgcDriver::GuestMemory::BumpCollectEpoch();
        if (writer == KeyWriter::RecordedFill && !FillKeyBytes(device, keys + KeyBytes, KeyBytes, 0xffu)) return std::shared_ptr<StorageTexture>{};
        if (writer == KeyWriter::FinishedKernel) {
            ClearKeys(device, layer, false);
            if (!SubmitAndFinish(AddressOf(keys), KeyBytes)) return std::shared_ptr<StorageTexture>{};
            AgcDriver::Graphics::DccKeyProof proof;
            static_cast<void>(AgcDriver::Graphics::ProvedClearKeys(AgcDriver::Graphics::DecodeTextureResource(whole), Layers * SurfaceBytes, proof));
            Require(AgcDriver::Graphics::Recorder::Active()->FinishedWriteOverlaps(AddressOf(keys), KeyBytes), "the key proof took the finished kernel from the recorder's list");
            Require(proof.UniformGeneration() == 0, "keys of two values gave a generation while a finished kernel was still in the recorder's list");
        }
        Dispatch(device, WriteFirstRowOfLayersCode, userData);
        auto image = StorageTexture::FindPending(AddressOf(block), SurfaceBytes);
        Require(image != nullptr && image->GuestBytes() == Layers * SurfaceBytes, "the pass over two layers left no pending image of both");
        return image;
    };
    const auto image = writeBothLayers(0xff);
    StoreKeys(keys, 0x00);
    Dispatch(device, ReadFirstRowOfLayersCode, userData);
    Require(StorageTexture::FindPending(AddressOf(block), SurfaceBytes) == image, "the read of both layers stored the pending results");
    RequireSampled(device, layer, 0x3f800000u, "a read of one layer whose clear the CPU staged before a read of both layers");
    AgcDriver::Graphics::FlushCachedTextures(device.Device());
    device.WaitIdle();
    static_cast<void>(writeBothLayers(0x00));
    RequireSampled(device, layer, 0x3f800000u, "a read of one layer that a pass wrote after the CPU had cleared its keys");
    AgcDriver::Graphics::FlushCachedTextures(device.Device());
    device.WaitIdle();
    for (const auto& [writer, name] : {std::pair{KeyWriter::None, "no write pending"}, std::pair{KeyWriter::RecordedFill, "a recorded fill of the other layer's keys"}, std::pair{KeyWriter::FinishedKernel, "a finished kernel that cleared them again"}}) {
        if (writeBothLayers(0x00, writer) == nullptr) continue;
        ClearKeys(device, {block, keys + KeyBytes, {}}, false);
        char what[256];
        std::snprintf(what, sizeof(what), "a read of a layer whose keys the CPU had cleared before a pass over both, with %s, behind a kernel's clear of the other layer's keys", name);
        RequireSampled(device, layer, 0x3f800000u, what);
        AgcDriver::Graphics::FlushCachedTextures(device.Device());
        device.WaitIdle();
    }
    for (const bool fill : {false, true}) {
        const auto both = writeBothLayers(0xff);
        StoreKeys(keys, 0x00);
        if (fill) FillTexels(*both, 1);
        else Dispatch(device, ReadFirstRowOfLayersCode, userData);
        ClearKeys(device, {block, keys + KeyBytes, {}}, false);
        RequireSampled(device, layer, 0x3f800000u, fill ? "a read of a layer whose clear the CPU staged, behind a fill of the other layer's texels and a kernel's clear of its keys" : "a read of a layer whose clear the CPU staged, behind a read of both layers and a kernel's clear of the other layer's keys");
        AgcDriver::Graphics::FlushCachedTextures(device.Device());
        device.WaitIdle();
    }
    const auto filled = writeBothLayers(0xff);
    if (FillKeyBytes(device, keys, Layers * KeyBytes, 0x00u)) {
        device.WaitIdle();
        StoreKeys(keys + KeyBytes, 0xff);
        FillTexels(*filled, 1);
        RequireSampled(device, layer, 0u, "a read of a layer behind a key fill of both layers and a fill of the other layer's texels");
    }
    AgcDriver::Graphics::FlushCachedTextures(device.Device());
    device.WaitIdle();
    const Surface second{block + SurfaceBytes, keys + KeyBytes, TextureDescriptor(block + SurfaceBytes, keys + KeyBytes)};
    for (std::uint32_t cleared = 0; cleared < Layers; ++cleared) {
        static_cast<void>(writeBothLayers(0xff));
        ClearKeys(device, {block, keys + cleared * KeyBytes, {}}, false);
        RequireSampled(device, layer, cleared == 0 ? 0u : 0x3f800000u, cleared == 0 ? "a read of the first layer behind a recorded kernel that clears its keys alone" : "a read of the first layer behind a recorded kernel that clears the keys of the second alone");
        RequireSampled(device, second, cleared == 1 ? 0u : 0x3f800000u, cleared == 1 ? "a read of the second layer behind a recorded kernel that clears its keys alone" : "a read of the second layer behind a recorded kernel that clears the keys of the first alone");
        AgcDriver::Graphics::FlushCachedTextures(device.Device());
        device.WaitIdle();
    }
    static_cast<void>(writeBothLayers(0xff));
    for (std::uint32_t index = 0; index < Layers; ++index) ClearKeys(device, {block, keys + index * KeyBytes, {}}, false);
    RequireSampled(device, layer, 0u, "a read of the first layer behind a recorded kernel that clears the keys of both");
    RequireSampled(device, second, 0u, "a read of the second layer behind a recorded kernel that clears the keys of both");
    AgcDriver::Graphics::FlushCachedTextures(device.Device());
    device.WaitIdle();
}

void RunGpuClears(AgcDriver::VulkanDevice& device, std::uint8_t* block) {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    for (const bool finish : {false, true}) {
        const auto surface = PrepareSurface(block);
        const auto pending = [&] { return StorageTexture::FindPending(AddressOf(surface.texels), SurfaceBytes); };
        WriteFirstRow(device, surface, finish);
        const auto image = pending();
        Require(image != nullptr, "the pass before a kernel's clear left no pending results at the surface");
        ClearKeys(device, surface, finish);
        Require(pending() != nullptr, "the kernel that clears the keys stored the pending results");
        RequireSampled(device, surface, 0u, finish ? "a read behind a finished kernel that clears the keys of a drawn surface" : "a read behind a recorded kernel that clears the keys of a drawn surface");
        const auto storeNextToKeys = [&] {
            surface.keys[KeyBytes] = static_cast<std::uint8_t>(surface.keys[KeyBytes] + 1u);
            AgcDriver::GuestMemory::BumpCollectEpoch();
        };
        storeNextToKeys();
        RequireSampled(device, surface, 0u, "a second read, behind a CPU store next to the cleared keys");
        WriteFirstRow(device, surface, finish);
        RequireSampled(device, surface, 0x3f800000u, finish ? "a read behind a finished pass over the cleared surface" : "a read behind a recorded pass over the cleared surface");
        storeNextToKeys();
        WriteFirstRow(device, surface, finish);
        ClearKeys(device, surface, finish);
        RequireSampled(device, surface, 0u, finish ? "a read behind the second finished clear" : "a read behind the second recorded clear");
        if (FillKeys(device, surface, 0xc0u, finish)) {
            ClearKeys(device, surface, finish);
            RequireSampled(device, surface, 0u, finish ? "a read behind a finished clear over a key fill" : "a read behind a recorded clear over a key fill");
            Require(FillKeys(device, surface, 0xc0u, finish), "the second key fill was not recorded");
            WriteFirstRow(device, surface, finish);
            ClearKeys(device, surface, finish);
            RequireSampled(device, surface, 0u, finish ? "a read behind a key fill, a pass and a finished clear" : "a read behind a key fill, a pass and a recorded clear");
        }
        device.WaitIdle();
        StoreKeys(surface.keys, 0xff);
        FillTexels(*image, StorageTexture::WholeImage);
        RequireSampled(device, surface, 0x3f800000u, "a read behind a fill of the texels");
        StoreKeys(surface.keys, 0x00);
        RequireSampled(device, surface, 0x3f800000u, "a read behind a fill of the texels and a clear the CPU staged");
        StoreKeys(surface.keys, 0xff);
        FillTexels(*image, StorageTexture::WholeImage);
        ClearKeys(device, surface, finish);
        RequireSampled(device, surface, 0u, finish ? "a read behind a fill of the texels and a finished clear" : "a read behind a fill of the texels and a recorded clear");
        AgcDriver::Graphics::FlushCachedTextures(device.Device());
        device.WaitIdle();
        Require(Count(surface.keys, KeyBytes, 0x00) == KeyBytes, "the keys do not hold the kernel's clear at the end");
        static_cast<void>(PrepareSurface(block));
        WriteFirstRow(device, surface, finish);
        ClearKeys(device, surface, finish);
        RequireSampled(device, surface, 0u, "a read behind a clear, before the CPU restores the keys");
        StoreKeys(surface.keys, 0xff);
        RequireSampled(device, surface, 0x3f800000u, "a read behind a clear that was read and keys the CPU restored");
        WriteFirstRow(device, surface, finish);
        Require(pending() != nullptr, "the pass under the restored keys left no pending results at the surface");
        StoreKeys(surface.keys, 0x00);
        RequireSampled(device, surface, 0x3f800000u, finish ? "a read behind a clear that was read, a finished pass under restored keys and a clear the CPU staged" : "a read behind a clear that was read, a recorded pass under restored keys and a clear the CPU staged");
        StoreKeys(surface.keys, 0xff);
        WriteFirstRow(device, surface, finish);
        ClearKeys(device, surface, finish);
        RequireSampled(device, surface, 0u, finish ? "a read behind a staged clear that was read, a finished pass under restored keys and a finished clear" : "a read behind a staged clear that was read, a recorded pass under restored keys and a recorded clear");
        AgcDriver::Graphics::FlushCachedTextures(device.Device());
        device.WaitIdle();
    }
}

}

int main(int argc, char** argv) {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (argc == 2 && std::strcmp(argv[1], "--gpu-clears") == 0) {
            GuestBlock block;
            RunGpuClears(*device, block.Data());
            RunLayerClears(*device, block.Data());
            std::puts("sampled reads behind clears of a kernel passed");
            return 0;
        }
        GuestBlock block;
        auto* texels = block.Data();
        auto* keys = texels + KeysOffset;
        std::memset(texels, 0x00, SurfaceBytes);
        const AgcDriver::Graphics::ColorTargetLayout layout(Side, Side, AgcDriver::Graphics::ColorTileMode::RenderTarget, 4);
        std::memset(texels + layout.Offset(1, 0), 0xff, SampleTexelBytes);
        std::memset(keys, 0xff, KeyBytes);
        const auto surface = AddressOf(texels);
        const auto texture = TextureDescriptor(texels, keys);
        const auto resource = AgcDriver::Graphics::DecodeTextureResource(texture);
        AgcDriver::GuestMemory::BumpCollectEpoch();
        std::vector<std::uint32_t> userData(24, 0u);
        std::vector<std::uint32_t> outputData(Threads * 4u, 0xdeadbeefu);
        const auto results = BufferDescriptor(outputData.data(), Threads * 16u);
        std::copy(results.begin(), results.end(), userData.begin());
        std::copy(texture.begin(), texture.end(), userData.begin() + 4);
        std::copy(PointSampler.begin(), PointSampler.end(), userData.begin() + 12);
        {
            std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
            std::vector<std::uint32_t> writeData(16, 0u);
            std::copy(texture.begin(), texture.end(), writeData.begin() + 4);
            AgcDriver::GuestMemory::BumpCollectEpoch();
            Dispatch(*device, WriteRowCode, writeData);
            const auto image = StorageTexture::FindPending(surface, SurfaceBytes);
            Require(image != nullptr, "the pass left no pending results at the surface");
            Require(image->UploadedKeys() == DccKeys::Uncompressed, "the pass did not draw under the settled keys");
            std::memset(keys, 0x00, KeyBytes);
            AgcDriver::GuestMemory::BumpCollectEpoch();
            Require(AgcDriver::Graphics::TextureClearKeys(resource, SurfaceBytes) == DccKeys::Clear0000, "the key bytes do not read a staged 0000 clear");
            Dispatch(*device, SampleSecondTexelCode, userData);
            Require(StorageTexture::FindPending(surface, SurfaceBytes) == nullptr, "the sampled read did not store the pending results: the lookup serves without them in guest memory");
            const auto written = Count(texels, SurfaceBytes, 0xff);
            const auto cleared = Count(texels, SurfaceBytes, 0x00);
            char message[320];
            std::snprintf(message, sizeof(message), "the sampled read stored %zu written and %zu cleared bytes of %zu, expected %zu written", written, cleared, SurfaceBytes, Threads * 4u + SampleTexelBytes);
            Require(written == Threads * 4u + SampleTexelBytes && cleared == SurfaceBytes - written, message);
            for (std::uint32_t index = 0; index < Threads * 4u; ++index) {
                std::snprintf(message, sizeof(message), "component %u of thread %u is 0x%08x, expected the drawn 0x3f800000 the staged clear does not cover", index % 4u, index / 4u, outputData[index]);
                Require(outputData[index] == 0x3f800000u, message);
            }
        }
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            AgcDriver::Graphics::FlushCachedTextures(device->Device());
        }
        device->WaitIdle();
        std::puts("staged clear sampled read tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
