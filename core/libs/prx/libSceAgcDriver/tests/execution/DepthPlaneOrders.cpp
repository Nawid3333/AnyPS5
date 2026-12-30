// Runs orders of events on a depth or stencil plane and compares the plane with a model of guest memory. Test branch only.
//   agc_driver_depth_plane_orders_tests ORDERS.txt        one line per order: PLANE LAYOUT ORDER; prints "ORDER ... | right" or what is wrong
// PLANE: d depth, s stencil. LAYOUT: 0 or 1 = array slice, g = PS4 tile modes, n = D32 without a stencil plane, u = D16 without one.
// D0 D1  a draw writes the whole 256x256 plane through surface 0 or 1 (same plane, other second plane)
// D2 D4  the same through a surface of 255 or 128 rows;  D3 through another slice, or another tile mode in layout g
// B0-B3  a draw that only tests;  S  a compute store of 32 texels through a plain image at the plane's address
// C  the CPU stores one texel;  R1 R2  the CPU stores one just before the first or second read of the plane in the next events ("unfired": no read came)
// F  StorageTexture::FlushPending;  G  FlushDepthPlanes;  M  memory is written back
// U W  the plane leaves the write watch as an import does, and comes back as after a settled import;  ( )  a queued read holds the plane between them
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanDeviceContext.hpp"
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
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Memory = AgcDriver::GuestMemory;
using AgcDriver::Graphics::TextureTileMode;
using DepthFastClearHarness::Draw;
using DepthFastClearHarness::Require;
using DepthFastClearHarness::Surface;

constexpr std::size_t Block = 65536;
constexpr VkExtent2D Whole{256, 256}, Shorter{256, 255}, Half{256, 128};
constexpr std::size_t Texels = 256u * 256u;
constexpr std::uint32_t RowTexels = 32;
constexpr std::size_t StoredTexel = 5000, LateTexel = 9000;
constexpr std::uint16_t Start = 3, Late = 150, FirstStore = 200;
alignas(256) constexpr std::array<std::uint32_t, 11> StoreOne{0x7e02020du, 0x7e04020cu, 0x7e0602f2u, 0xf0201108u, 0x00010300u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 11> StoreFour{0x7e02020du, 0x7e04020cu, 0x7e060284u, 0xf0201108u, 0x00010300u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u};

void* AllocateWatched(std::size_t bytes) {
#ifdef _WIN32
    void* block = GuestArena::GuestArenaAllocate_nid_postfix(bytes, Block);
    GuestArena::GuestArenaCommit_nid_postfix(block, bytes, PAGE_READWRITE, bytes);
#else
    void* raw = mmap(nullptr, bytes + Block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Require(raw != MAP_FAILED, "cannot map a plane");
    void* block = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(raw) + Block - 1) & ~static_cast<std::uintptr_t>(Block - 1));
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, bytes);
#endif
    GuestAllocations::Mutation().Add(block, bytes, true, true, true);
    return block;
}

class QueuedRead {
public:
    QueuedRead(std::uint64_t address, std::size_t bytes) {
        Queue().Enqueue([this] {
            running.release();
            static_cast<void>(finish.try_acquire_for(std::chrono::seconds(30)));
        }, {});
        running.acquire();
        Queue().Enqueue([] {}, {}, 0, {}, {{address, address + bytes}});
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

struct Plane {
    std::byte* memory = nullptr;
    bool stencil = false;
    bool unorm16 = false;
    std::size_t Bytes() const { return Texels * (stencil ? 1u : unorm16 ? 2u : 4u); }
    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(memory); }
    static std::uint16_t Unorm(std::uint32_t value) { return static_cast<std::uint16_t>((value * 65535u + 128u) / 256u); }
    void Set(std::size_t texel, std::uint16_t value) const {
        const auto depth = static_cast<float>(value) / 256.0f;
        if (stencil) reinterpret_cast<volatile std::uint8_t*>(memory)[texel] = static_cast<std::uint8_t>(value);
        else if (unorm16) reinterpret_cast<volatile std::uint16_t*>(memory)[texel] = Unorm(value);
        else reinterpret_cast<volatile float*>(memory)[texel] = depth;
    }
    std::uint16_t Get(std::size_t texel) const {
        if (stencil) return std::to_integer<std::uint8_t>(memory[texel]);
        if (unorm16) {
            std::uint16_t held;
            std::memcpy(&held, memory + texel * 2u, 2u);
            const auto value = static_cast<std::uint32_t>((held * 256u + 32767u) / 65535u);
            return Unorm(value) == held ? static_cast<std::uint16_t>(value) : std::uint16_t{999};
        }
        float depth;
        std::memcpy(&depth, memory + texel * 4u, 4u);
        const auto scaled = depth * 256.0f;
        return scaled >= 0.0f && scaled <= 256.0f && scaled == static_cast<float>(static_cast<int>(scaled)) ? static_cast<std::uint16_t>(scaled) : std::uint16_t{999};
    }
};

struct LateStore {
    Plane plane;
    int reads = 0;
};
LateStore late;

void StoreBeforeRead(std::uint64_t address, std::size_t bytes) {
    if (late.reads == 0 || address >= late.plane.Address() + late.plane.Bytes() || address + bytes <= late.plane.Address()) return;
    if (--late.reads != 0) return;
    late.plane.Set(LateTexel, Late);
    Memory::BumpCollectEpoch();
}

class Runner {
public:
    Runner(AgcDriver::VulkanDevice& target, bool stencilPlane, char layoutKind) : device(target), shaders(DepthFastClearHarness::Compile(target)), reader(shaders), stencil(stencilPlane), layout(layoutKind) {
        elsewhere = {reinterpret_cast<std::uintptr_t>(AllocateWatched(Block)), 0, 0, false, VK_FORMAT_D32_SFLOAT, 0, 0, Swizzle};
        const auto fresh = [&](const auto& event) {
            begin();
            event();
            read();
            std::vector<std::size_t> changed;
            for (std::size_t texel = 0; texel < Texels; ++texel) if (plane.Get(texel) != Start) changed.push_back(texel);
            return changed;
        };
        row = fresh([&] { storeRow(); });
        shorter = fresh([&] { draw(2, 10u, true); });
        Require(row.size() == RowTexels && shorter.size() == 255u * 256u, "the texels of a stored row and of the shorter surface are not where they belong: " + std::to_string(row.size()) + " " + std::to_string(shorter.size()));
        inShorter.assign(Texels, false);
        for (const auto texel : shorter) inShorter[texel] = true;
        const auto half = fresh([&] { draw(4, 10u, true); });
        Require(half.size() == 128u * 256u, "the texels of the half surface are not where they belong: " + std::to_string(half.size()));
        inHalf.assign(Texels, false);
        for (const auto texel : half) inHalf[texel] = true;
    }

    std::string Run(const std::string& order) {
        begin();
        std::vector<std::uint16_t> model(Texels, Start), other(Texels, Start);
        const auto put = [&](std::size_t texel, std::uint16_t value) { model[texel] = other[texel] = value; };
        std::vector<std::unique_ptr<SecondRead>> seconds;
        std::unique_ptr<const QueuedRead> held;
        std::size_t last = 0;
        std::uint16_t value = 10, stored = FirstStore;
        bool fired = true;
        for (std::size_t at = 0; at < order.size(); ++at) {
            const char event = order[at];
            const bool armed = late.reads != 0;
            const auto index = event == 'D' || event == 'B' || event == 'R' ? static_cast<std::size_t>(order.at(++at) - '0') : 0u;
            if (event == '(') held = std::make_unique<const QueuedRead>(plane.Address(), plane.Bytes());
            if (event == ')') held.reset();
            if (event == 'Q') {
                seconds.push_back(std::make_unique<SecondRead>(SecondRead{model, {}}));
                AgcDriver::DriverDetail::DrawPipeline::Queue0().Enqueue([this, second = seconds.back().get()] {
                    static_cast<void>(AgcDriver::Graphics::StorageTexture::FlushPending(plane.Address(), plane.Bytes()));
                    device.WaitIdle();
                    for (std::size_t texel = 0; texel < Texels; ++texel) second->seen.push_back(plane.Get(texel));
                }, {}, 0, {}, {{plane.Address(), plane.Address() + plane.Bytes()}});
                while (held == nullptr && AgcDriver::DriverDetail::DrawPipeline::Queue0().Outstanding() != 0u) std::this_thread::yield();
            }
            if (event == 'D') {
                draw(last = index, ++value, true);
                for (std::size_t texel = 0; texel < Texels; ++texel) if (covers(index, texel)) put(texel, value);
            }
            if (event == 'B') draw(index, 251u, false);
            if (event == 'S') {
                storeRow();
                for (const auto texel : row) put(texel, stencil ? 4u : 256u);
            }
            if (event == 'C') {
                plane.Set(StoredTexel, ++stored);
                Memory::BumpCollectEpoch();
                put(StoredTexel, stored);
            }
            if (event == 'F') static_cast<void>(AgcDriver::Graphics::StorageTexture::FlushPending(plane.Address(), plane.Bytes()));
            if (event == 'G') static_cast<void>(AgcDriver::Graphics::FlushDepthPlanes(plane.Address(), plane.Bytes()));
            if (event == 'U') static_cast<void>(Memory::ImportWatched(plane.Address(), plane.Bytes(), [] { return true; }, false));
            if (event == 'W' && !AgcDriver::Graphics::DepthSurfacePendingResultsOverlap(plane.Address(), plane.Bytes())) {
                const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{plane.Address(), plane.Address() + plane.Bytes()}}};
                Memory::RewatchSettled(range);
            }
            if (event == 'M') read();
            if (event == 'R') {
                late = {plane, static_cast<int>(index)};
                Memory::SetReadGuards(&StoreBeforeRead, &StoreBeforeRead);
                fired = false;
                continue;
            }
            if (armed && late.reads == 0) {
                fired = true;
                if (event == 'D' || event == 'S') other[LateTexel] = Late;
                else put(LateTexel, Late);
            }
        }
        held.reset();
        late.reads = 0;
        Memory::SetReadGuards(nullptr, nullptr);
        if (!fired) return "unfired";
        std::string wrong;
        for (const auto& second : seconds) {
            std::map<std::pair<std::uint16_t, std::uint16_t>, std::size_t> misread;
            for (std::size_t texel = 0; texel < Texels; ++texel) {
                if (texel != StoredTexel && texel != LateTexel && second->seen[texel] != second->want[texel]) ++misread[{second->want[texel], second->seen[texel]}];
            }
            for (const auto& [pair, count] : misread) wrong += " read" + std::to_string(pair.first) + "is" + std::to_string(pair.second) + ":" + std::to_string(count);
        }
        std::map<std::uint16_t, std::pair<std::size_t, std::size_t>> want;
        for (std::size_t texel = 0; texel < Texels; ++texel) {
            if (!covers(last, texel)) continue;
            if (model[texel] == other[texel]) ++want[model[texel]].first;
            ++want[model[texel]].second;
            if (model[texel] != other[texel]) ++want[other[texel]].second;
        }
        for (const auto& [content, range] : want) {
            const auto samples = draw(last, content, false);
            if (samples < range.first || samples > range.second) wrong += " samples" + std::to_string(content) + ":" + std::to_string(samples) + "/" + std::to_string(range.second);
        }
        read();
        std::map<std::pair<std::uint16_t, std::uint16_t>, std::size_t> bad;
        for (std::size_t texel = 0; texel < Texels; ++texel) {
            const auto held = plane.Get(texel);
            if (held != model[texel] && held != other[texel]) ++bad[{model[texel], held}];
        }
        for (const auto& [pair, count] : bad) wrong += " memory" + std::to_string(pair.first) + "is" + std::to_string(pair.second) + ":" + std::to_string(count);
        return wrong.empty() ? "right last " + std::to_string(value) : "last " + std::to_string(value) + wrong;
    }

private:
    struct SecondRead {
        std::vector<std::uint16_t> want, seen;
    };

    bool covers(std::size_t index, std::size_t texel) const { return index == 2u ? inShorter[texel] : index != 4u || inHalf[texel]; }

    void begin() {
        plane = {static_cast<std::byte*>(AllocateWatched(Texels * 4u)), stencil, layout == 'u'};
        for (std::size_t texel = 0; texel < Texels; ++texel) plane.Set(texel, Start);
        for (std::size_t index = 0; index < surfaces.size(); ++index) {
            const auto own = reinterpret_cast<std::uintptr_t>(AllocateWatched(Texels * 4u));
            auto& surface = surfaces[index];
            surface = {stencil ? own : plane.Address(), stencil ? plane.Address() : own, 0, false, VK_FORMAT_D32_SFLOAT_S8_UINT, 0, 0, Swizzle};
            if (layout == 'n' || layout == 'u') surface = {plane.Address(), 0, 0, false, layout == 'u' ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT, 0, 0, Swizzle};
            if (layout == 'g') surface.gcnTileMode = index == 3u ? TextureTileMode::kGcnDepth2D256 : TextureTileMode::kGcnDepth2D64;
            else surface.slice = index == 3u ? 2u : layout == 'n' || layout == 'u' ? 0u : static_cast<std::uint32_t>(layout - '0');
        }
        Memory::BumpCollectEpoch();
    }

    std::uint32_t draw(std::size_t index, std::uint16_t value, bool writes) {
        alignas(256) static std::array<std::byte, Texels * 4u> pixels{};
        const auto compare = writes ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_EQUAL;
        DepthFastClearHarness::DrawOptions options{.depthTest = !stencil, .depthWrite = !stencil && writes, .depthCompare = compare, .stencilTest = stencil};
        if (stencil) options.stencil = {VK_STENCIL_OP_KEEP, writes ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, compare, 0xffu, writes ? 0xffu : 0u, value};
        else options.minDepth = options.maxDepth = static_cast<float>(value) / 256.0f;
        const auto extent = index == 2u ? Shorter : index == 4u ? Half : Whole;
        return Draw(device, shaders, surfaces[index], options, extent, std::span(pixels).first(static_cast<std::size_t>(extent.width) * extent.height * 4u));
    }

    void storeRow() {
        const auto& code = stencil ? StoreFour : StoreOne;
        const auto address = plane.Address();
        std::vector<std::uint32_t> userData(16, 0u);
        const std::array<std::uint32_t, 8> texture{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | ((stencil ? 5u : layout == 'u' ? 7u : 22u) << 20u) | ((255u & 3u) << 30u), (255u >> 2u) | (255u << 14u), 0xfacu | (Swizzle << 20u) | (9u << 28u), 0u, 0u, 0u, 0u};
        std::copy(texture.begin(), texture.end(), userData.begin() + 4);
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
        const ShaderRecompiler::ShaderComputeStageInfo compute{{RowTexels, 1, 1}, 0, {false, false, false}, false, 1};
        ShaderRecompiler::RecompileRequest request{{ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}}, {32, 0, userData, compute, std::nullopt, std::nullopt, memory}, device.Target(), {0, 0, 0, 128}};
        request.useCache = false;
        device.Dispatch(ShaderRecompiler::Recompile(request), 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
        device.WaitIdle();
    }

    void read() {
        std::vector<std::uint32_t> userData(4, 0u);
        const auto buffer = DepthFastClearHarness::BufferDescriptor(plane.memory, 16u, static_cast<std::uint32_t>(plane.Bytes() / 16u));
        std::copy(buffer.begin(), buffer.end(), userData.begin());
        const auto& code = DepthFastClearHarness::VertexCode;
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
        ShaderRecompiler::RecompileRequest request{{ShaderRecompiler::ShaderStage::Vertex, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}}, {32, 0, userData, std::nullopt, std::nullopt, ShaderRecompiler::ShaderVertexStageInfo{}, memory}, device.Target(), {0, 0, 0, 64}};
        request.useCache = false;
        reader.vertex = ShaderRecompiler::Recompile(request);
        Draw(device, reader, elsewhere, {.depthTest = false});
    }

    static constexpr std::uint32_t Swizzle = AgcDriver::Graphics::XorSwizzleMode(TextureTileMode::kZ64KBX);
    AgcDriver::VulkanDevice& device;
    DepthFastClearHarness::Shaders shaders, reader;
    Surface elsewhere{};
    bool stencil;
    char layout;
    Plane plane;
    std::array<Surface, 5> surfaces{};
    std::vector<std::size_t> row, shorter;
    std::vector<bool> inShorter, inHalf;
};

}

int main(int argc, char** argv) {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        Require(argc == 2, "usage: agc_driver_depth_plane_orders_tests ORDERS.txt");
        std::ifstream orders(argv[1]);
        Require(orders.good(), "cannot open the orders");
        std::map<std::string, std::unique_ptr<Runner>> runners;
        std::string plane, layout;
        for (std::string order; orders >> plane >> layout >> order;) {
            std::string result;
            try {
                auto& runner = runners[plane + layout];
                if (!runner) runner = std::make_unique<Runner>(*device, plane == "s", layout.at(0));
                result = runner->Run(order);
            } catch (const std::exception& error) {
                late.reads = 0;
                Memory::SetReadGuards(nullptr, nullptr);
                result = std::string("throws ") + error.what();
            }
            std::cout << "ORDER " << plane << " " << layout << " " << order << " | " << result << std::endl;
        }
        std::cout << "ORDERS DONE" << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        std::_Exit(0);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        std::_Exit(1);
    }
}
