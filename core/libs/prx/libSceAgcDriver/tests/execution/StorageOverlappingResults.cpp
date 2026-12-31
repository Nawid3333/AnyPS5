#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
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
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Memory = AgcDriver::GuestMemory;

constexpr std::size_t Block = 65536;
constexpr std::uint32_t Width = 256;
constexpr std::size_t Bytes = std::size_t{Width} * 256u * sizeof(float);
constexpr std::uint32_t StoredTexels = 32;
constexpr std::uint32_t Format32Float = 22;
constexpr std::uint32_t Type2D = 9;
constexpr std::uint32_t TileRenderX64KiB = 27;
constexpr float Written = 0.25f;
alignas(256) constexpr std::array<std::uint32_t, 11> StoreOne{0x7e02020du, 0x7e04020cu, 0x7e0602f2u, 0xf0201108u, 0x00010300u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 11> StoreHalf{0x7e02020du, 0x7e04020cu, 0x7e0602f0u, 0xf0201108u, 0x00010300u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u};

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("storage overlapping results: " + message);
}

std::byte* AllocateSurface() {
#ifdef _WIN32
    void* surface = GuestArena::GuestArenaAllocate_nid_postfix(Bytes, Block);
    Require(surface != nullptr, "cannot allocate a surface");
    GuestArena::GuestArenaCommit_nid_postfix(surface, Bytes, PAGE_READWRITE, Bytes);
#else
    void* raw = mmap(nullptr, Bytes + Block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Require(raw != MAP_FAILED, "cannot map a surface");
    void* surface = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(raw) + Block - 1) & ~static_cast<std::uintptr_t>(Block - 1));
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(surface, Bytes);
#endif
    std::memset(surface, 0, Bytes);
    GuestAllocations::Mutation().Add(surface, Bytes, true, true, true);
    Memory::BumpCollectEpoch();
    return static_cast<std::byte*>(surface);
}

class QueuedRead {
public:
    explicit QueuedRead(const std::byte* surface) {
        Queue().Enqueue([this] {
            running.release();
            static_cast<void>(finish.try_acquire_for(std::chrono::seconds(30)));
        }, {});
        running.acquire();
        const auto address = reinterpret_cast<std::uintptr_t>(surface);
        Queue().Enqueue([] {}, {}, 0, {}, {{address, address + Bytes}});
    }
    ~QueuedRead() {
        finish.release();
        while (Queue().Outstanding() != 0u) std::this_thread::yield();
    }
    QueuedRead(const QueuedRead&) = delete;
    QueuedRead& operator=(const QueuedRead&) = delete;

private:
    static AgcDriver::DriverDetail::DrawPipeline& Queue() { return AgcDriver::DriverDetail::DrawPipeline::Queue0(); }
    std::binary_semaphore running{0}, finish{0};
};

struct Case {
    const char* name;
    std::uint32_t olderRows;
    std::uint32_t newerRows;
    std::optional<std::size_t> writtenBetween;
    std::optional<std::size_t> writtenAfter;
    std::uint32_t newerRow = 0;
};

class Runner {
public:
    explicit Runner(AgcDriver::VulkanDevice& device) : device(device) {}

    std::string Run(const Case& test) {
        std::vector<std::function<void(std::byte*)>> steps;
        steps.emplace_back([&](std::byte* surface) { store(surface, test.olderRows, 0, StoreOne); });
        if (test.writtenBetween) steps.emplace_back([&](std::byte* surface) { write(surface + *test.writtenBetween); });
        steps.emplace_back([&](std::byte* surface) { store(surface, test.newerRows, test.newerRow, StoreHalf); });
        if (test.writtenAfter) steps.emplace_back([&](std::byte* surface) { write(surface + *test.writtenAfter); });
        const auto* settled = AllocateSurface();
        for (const auto& step : steps) {
            step(const_cast<std::byte*>(settled));
            flush(settled);
        }
        auto* surface = AllocateSurface();
        {
            const QueuedRead held(surface);
            for (const auto& step : steps) step(surface);
        }
        flush(surface);
        const bool sharesBlock = test.writtenAfter && *test.writtenAfter < Block;
        const auto from = sharesBlock ? *test.writtenAfter : 0u;
        const auto to = sharesBlock ? from + sizeof(Written) : Bytes;
        std::size_t wrong = 0;
        for (auto at = from; at < to; at += sizeof(float)) wrong += std::memcmp(surface + at, settled + at, sizeof(float)) != 0 ? 1u : 0u;
        return wrong == 0 ? std::string{} : "\n  " + std::string(test.name) + ": " + std::to_string(wrong) + " texels in memory differ from the same steps stored one at a time";
    }

private:
    static void write(std::byte* texel) {
        std::memcpy(texel, &Written, sizeof(Written));
        Memory::BumpCollectEpoch();
    }

    void flush(const std::byte* surface) {
        Memory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(surface), Bytes);
        device.WaitIdle();
    }

    void store(std::byte* surface, std::uint32_t rows, std::uint32_t row, std::span<const std::uint32_t> code) {
        const auto address = reinterpret_cast<std::uintptr_t>(surface);
        std::vector<std::uint32_t> userData(16, 0u);
        const std::array<std::uint32_t, 8> texture{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Format32Float << 20u) | (((Width - 1u) & 3u) << 30u), ((Width - 1u) >> 2u) | ((rows - 1u) << 14u), 0xfacu | (TileRenderX64KiB << 20u) | (Type2D << 28u), 0u, 0u, 0u, 0u};
        std::ranges::copy(texture, userData.begin() + 4);
        userData[13] = row;
        const auto begin = reinterpret_cast<std::uintptr_t>(code.data());
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{begin, std::as_bytes(code)}}};
        const ShaderRecompiler::ShaderComputeStageInfo compute{{StoredTexels, 1, 1}, 0, {false, false, false}, false, 1};
        ShaderRecompiler::RecompileRequest request{{ShaderRecompiler::ShaderStage::Compute, begin, code, 0, {}}, {32, 0, userData, compute, std::nullopt, std::nullopt, memory}, device.Target(), {0, 0, 0, 128}};
        request.useCache = false;
        device.Dispatch(ShaderRecompiler::Recompile(request), 1, 1, 1, {}, begin);
        device.WaitIdle();
    }

    AgcDriver::VulkanDevice& device;
};

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        constexpr std::size_t nextBlock = Block + 0x9000;
        constexpr std::array<Case, 10> cases{{
            {"a smaller image over a larger one", 256, 128, {}, {}},
            {"a larger image over a smaller one", 128, 256, {}, {}},
            {"a smaller image over a larger one, the next block written between them", 256, 128, nextBlock, {}},
            {"a smaller image over a larger one, the next block written after both", 256, 128, {}, nextBlock},
            {"a larger image over a smaller one, the next block written after both", 128, 256, {}, nextBlock},
            {"a smaller image over a larger one, their block written after both", 256, 128, {}, 0x9000},
            {"other texels of a smaller image", 256, 128, {}, {}, 64},
            {"other texels of a larger image", 128, 256, {}, {}, 64},
            {"a smaller image bound and not written", 256, 128, {}, {}, 300},
            {"a larger image bound and not written", 128, 256, {}, {}, 300},
        }};
        Runner runner(*device);
        std::string failures;
        for (const auto& test : cases) failures += runner.Run(test);
        Require(failures.empty(), "results of two pending images over the same memory are lost:" + failures);
        std::cout << "Storage overlapping results tests passed" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
