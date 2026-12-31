#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libkernel/include/Api.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanDeviceContext.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

using DepthFastClearHarness::DrawOptions;
using DepthFastClearHarness::Require;
using DepthFastClearHarness::Surface;

constexpr std::size_t Unit = 0x10000;
constexpr std::size_t HalfPlaneBytes = 2u * Unit;
constexpr std::size_t FloatPlaneBytes = 4u * Unit;
constexpr VkExtent2D Extent{256, 256}, Smaller{192, 200}, Smallest{128, 160};
constexpr std::uint32_t Texels = Extent.width * Extent.height;
constexpr std::uint32_t WarmFrames = 3;
constexpr std::uint32_t CountedFrames = 8;
constexpr int CpuGpuReadWrite = 0x33;
constexpr int Fixed = 0x10;
constexpr std::uint16_t OldDepth = 0x4000, NewDepth = 0xc000;
constexpr std::uint8_t OldStencil = 3, NewStencil = 7;
alignas(256) std::array<std::byte, Texels * 4u> Pixels{};

class DirectMemory {
public:
    explicit DirectMemory(std::size_t size) : bytes(size) { Require(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, bytes, Unit, 0, &physical) == 0, "cannot allocate direct memory"); }
    ~DirectMemory() { sceKernelReleaseDirectMemory(physical, bytes); }
    DirectMemory(const DirectMemory&) = delete;
    DirectMemory& operator=(const DirectMemory&) = delete;

    std::byte* Map(std::byte* at = nullptr) const {
        void* mapped = at;
        Require(sceKernelMapDirectMemory(&mapped, bytes, CpuGpuReadWrite, at == nullptr ? 0 : Fixed, physical, Unit) == 0, "cannot map direct memory");
        return static_cast<std::byte*>(mapped);
    }
    void Unmap(std::byte* at) const { Require(sceKernelMunmap(reinterpret_cast<std::uint64_t>(at), bytes) == 0, "cannot unmap direct memory"); }

    template<typename TValue>
    void Store(TValue value) const {
        auto* at = Map();
        std::fill_n(reinterpret_cast<TValue*>(at), bytes / sizeof(TValue), value);
        Unmap(at);
    }

private:
    std::size_t bytes;
    std::int64_t physical = 0;
};

class Runner {
public:
    explicit Runner(AgcDriver::VulkanDevice& target) : device(target), shaders(DepthFastClearHarness::Compile(target)) {
        for (std::uint32_t plane = 0; plane < WarmFrames + CountedFrames; ++plane) {
            memory.push_back(std::make_unique<DirectMemory>(FloatPlaneBytes));
            planes.push_back(memory.back()->Map());
        }
    }
    ~Runner() {
        clear();
        for (std::size_t plane = 0; plane < planes.size(); ++plane) sceKernelMunmap(reinterpret_cast<std::uint64_t>(planes[plane]), FloatPlaneBytes);
    }
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    void Depth(std::size_t plane, VkExtent2D extent) {
        draw({address(planes[plane]), 0, 0, false, VK_FORMAT_D32_SFLOAT, 0, 0, 24u}, {.depthWrite = true, .depthCompare = VK_COMPARE_OP_ALWAYS, .minDepth = 0.25f, .maxDepth = 0.25f}, extent);
    }

    void Color(std::size_t plane) {
        auto state = DepthFastClearHarness::TargetState({}, {.depthTest = false}, Extent, std::span(planes[plane], FloatPlaneBytes));
        state.depth.reset();
        device.Draw(state, DepthFastClearHarness::DrawTriangles(), DepthFastClearHarness::Stages(device, shaders));
    }

    template<typename TFrame>
    void Expect(const std::string& name, std::uint64_t expected, const TFrame& frame) {
        clear();
        std::uint64_t before = 0;
        for (std::uint32_t index = 0; index < WarmFrames + CountedFrames; ++index) {
            if (index == WarmFrames) before = AgcDriver::Graphics::DepthSurfacesReleased();
            frame(index);
            device.WaitIdle();
            AgcDriver::Graphics::Recorder::CountPresent();
        }
        const auto released = AgcDriver::Graphics::DepthSurfacesReleased() - before;
        report(released == expected, name + ": " + std::to_string(released) + " depth surfaces freed in " + std::to_string(CountedFrames) + " frames, expected " + std::to_string(expected));
    }

    void ReplacePlane(bool stencil, bool otherFirst) {
        clear();
        const DirectMemory depths(HalfPlaneBytes), stencils(HalfPlaneBytes), replacement(HalfPlaneBytes);
        depths.Store(OldDepth);
        stencils.Store(OldStencil);
        if (stencil) replacement.Store(NewStencil);
        else replacement.Store(NewDepth);
        auto* const depthAt = depths.Map();
        auto* const stencilAt = stencils.Map();
        AgcDriver::GuestMemory::BumpCollectEpoch();
        const Surface surface{address(depthAt), address(stencilAt), 0, false, VK_FORMAT_D16_UNORM_S8_UINT, 0, 0, 24u};
        DrawOptions read;
        if (stencil) {
            read.depthTest = false;
            read.stencilTest = true;
            read.stencil = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, NewStencil};
        }
        const auto before = draw(surface, read, Extent);
        AgcDriver::Graphics::RetireDepthSurfaces(vulkan(), surface.depth, HalfPlaneBytes);
        auto* const replaced = stencil ? stencilAt : depthAt;
        (stencil ? stencils : depths).Unmap(replaced);
        const bool returned = replacement.Map(replaced) == replaced;
        AgcDriver::GuestMemory::BumpCollectEpoch();
        if (otherFirst) Depth(0, Extent);
        const auto after = draw(surface, read, Extent);
        clear();
        replacement.Unmap(replaced);
        (stencil ? depths : stencils).Unmap(stencil ? depthAt : stencilAt);
        report(before == 0u && returned && after == Texels, std::string("the ") + (stencil ? "stencil" : "depth") + " plane of a retired surface mapped to other memory" + (otherFirst ? ", then another surface made" : "") + ": " + std::to_string(before) + " texels pass before it, " + std::to_string(after) + " of " + std::to_string(Texels) + " after it");
    }

    bool Passed() const { return passed; }

private:
    static std::uint64_t address(const std::byte* at) { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(at)); }

    VkDevice vulkan() const { return AgcDriver::VulkanDeviceTestAccess::ContextOf(device).device; }

    void clear() {
        device.WaitIdle();
        AgcDriver::Graphics::ClearDepthSurfaces(vulkan());
    }

    std::uint32_t draw(const Surface& surface, const DrawOptions& options, VkExtent2D extent) {
        return DepthFastClearHarness::Draw(device, shaders, surface, options, extent, std::span(Pixels).first(static_cast<std::size_t>(extent.width) * extent.height * 4u));
    }

    void report(bool right, const std::string& text) {
        std::cout << (right ? "right: " : "WRONG: ") << text << std::endl;
        passed = passed && right;
    }

    AgcDriver::VulkanDevice& device;
    DepthFastClearHarness::Shaders shaders;
    std::vector<std::unique_ptr<DirectMemory>> memory;
    std::vector<std::byte*> planes;
    bool passed = true;
};

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        Runner run(*device);
        run.Expect("one depth target under a color target", 0, [&](std::uint32_t) { run.Depth(0, Extent); run.Color(0); });
        run.Expect("two depth targets, each under a color target", 0, [&](std::uint32_t) { run.Depth(0, Extent); run.Color(0); run.Depth(1, Extent); run.Color(1); });
        run.Expect("two extents at one address", 0, [&](std::uint32_t) { run.Depth(0, Smaller); run.Depth(0, Extent); });
        run.Expect("two extents at one address, a color target after each", 0, [&](std::uint32_t) { run.Depth(0, Smaller); run.Color(0); run.Depth(0, Extent); run.Color(0); });
        run.Expect("two extents at one address and another depth target under a color target", 0, [&](std::uint32_t) { run.Depth(0, Smaller); run.Depth(0, Extent); run.Depth(1, Extent); run.Color(1); });
        run.Expect("three extents at one address", 0, [&](std::uint32_t) { run.Depth(0, Smaller); run.Depth(0, Extent); run.Depth(0, Smallest); });
        run.Expect("a depth target at a new address in every frame, under a color target", CountedFrames, [&](std::uint32_t frame) { run.Depth(frame, Extent); run.Color(frame); });
        for (const bool stencil : {false, true}) {
            for (const bool otherFirst : {true, false}) run.ReplacePlane(stencil, otherFirst);
        }
        Require(run.Passed(), "depth surfaces are not kept, freed or loaded as they must be");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
