#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libkernel/include/Api.hpp"
#include "Cover_frag_spv.h"
#include "Cover_vert_spv.h"
#include "DepthFastClearHarness.hpp"
#include "Recompiler.hpp"
#include "VulkanDeviceContext.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::StorageTexture;
using DepthFastClearHarness::DrawOptions;
using DepthFastClearHarness::Require;
using DepthFastClearHarness::Surface;
using ShaderRecompiler::ShaderStage;

constexpr VkExtent2D PlaneExtent{384, 200};
constexpr std::size_t PlaneTexels = std::size_t{384} * 200;
constexpr std::size_t Block = 65536;
constexpr std::size_t PlaneBytes = 6 * Block;
constexpr std::size_t UnitTexels = Block / sizeof(float);
constexpr std::uint32_t ImageWidth = 64;
constexpr std::uint32_t ImageHeight = 32;
constexpr std::size_t ImageBytes = std::size_t{ImageWidth} * ImageHeight * 4u;
constexpr std::uint32_t ImageTexels = 32;
constexpr std::uint32_t Half = 0x38003800u;
constexpr std::uint32_t One = 0x3c003c00u;
constexpr std::size_t HtileBytes = 65536;
constexpr std::uint32_t Format8888UNorm = 56;
constexpr std::uint32_t Format32Float = 22;
constexpr std::uint32_t Type2D = 9;
constexpr std::uint32_t Type2DArray = 13;
constexpr std::uint32_t ArraySide = 128;
constexpr std::uint32_t ArrayLayers = 2;
constexpr float Older = 0.25f;
constexpr float Newer = 0.5f;
constexpr float Title = 0.125f;
constexpr float Before = 0.75f;
alignas(256) constexpr std::array<std::uint32_t, 5> StoreCode{0x7e020280, 0x7e04020c, 0xf0201108, 0x00010200, 0xbf810000};
alignas(256) std::array<std::byte, PlaneTexels * 4u> Colors{};
alignas(256) std::array<std::uint32_t, HtileBytes / 4u> Htile{};

float* MapView(std::int64_t physical, std::size_t bytes = PlaneBytes) {
    void* mapped = nullptr;
    Require(sceKernelMapDirectMemory(&mapped, bytes, 0x33, 0, physical, Block) == 0, "cannot map the direct memory");
    return static_cast<float*>(mapped);
}

struct Scene {
    AgcDriver::VulkanDevice& device;
    const DepthFastClearHarness::Shaders& shaders;
    float* here = nullptr;
    float* there = nullptr;

    Scene(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, bool stored = true, std::size_t slices = 1) : device(device), shaders(shaders) {
        std::int64_t physical = 0;
        Require(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, slices * PlaneBytes, Block, 0, &physical) == 0, "cannot allocate the direct memory");
        here = MapView(physical, slices * PlaneBytes);
        there = MapView(physical, slices * PlaneBytes);
        Require(here != there, "the second view has the first one's address");
        if (!stored) return;
        Draw(here, Before);
        Save(here);
        Require(Held(Before) == UnitTexels, "a depth plane alone was not stored");
    }

    void Draw(const float* view, float value, VkCompareOp compare = VK_COMPARE_OP_ALWAYS, std::uint64_t htile = 0, std::optional<VkRect2D> scissor = std::nullopt) const {
        const Surface surface{reinterpret_cast<std::uintptr_t>(view), 0, htile, false, VK_FORMAT_D32_SFLOAT, 0, 0, AgcDriver::Graphics::XorSwizzleMode(AgcDriver::Graphics::TextureTileMode::kZ64KBX)};
        const bool write = compare == VK_COMPARE_OP_ALWAYS;
        const DrawOptions options{.depthWrite = write, .depthCompare = compare, .minDepth = value, .maxDepth = value, .scissor = scissor};
        const auto drawn = DepthFastClearHarness::Draw(device, shaders, surface, options, PlaneExtent, Colors);
        Require(!write || scissor || drawn == PlaneTexels, "a depth draw did not cover the plane");
    }

    void StorePlane(const float* view, float value, std::uint32_t lastSlice = 0) const {
        const auto swizzle = AgcDriver::Graphics::XorSwizzleMode(AgcDriver::Graphics::TextureTileMode::kZ64KBX);
        store(view, {(Format32Float << 20u) | (((PlaneExtent.width - 1u) & 3u) << 30u), ((PlaneExtent.width - 1u) >> 2u) | ((PlaneExtent.height - 1u) << 14u), 0x204u | (swizzle << 20u) | ((lastSlice == 0 ? Type2D : Type2DArray) << 28u), lastSlice}, std::bit_cast<std::uint32_t>(value));
        device.WaitIdle();
    }

    std::shared_ptr<StorageTexture> StoreArray(const float* view) const {
        store(view, {(Format8888UNorm << 20u) | (((ArraySide - 1u) & 3u) << 30u), ((ArraySide - 1u) >> 2u) | ((ArraySide - 1u) << 14u), 0xfacu | (Type2DArray << 28u), ArrayLayers - 1u}, Half);
        device.WaitIdle();
        auto image = Pending(view);
        Require(image != nullptr && image->TrackedUnits() == ArrayLayers, "the storage image does not keep its layers apart");
        return image;
    }

    void StoreImage(const float* view, std::uint32_t color = Half, bool wait = true) const {
        store(view, {(Format8888UNorm << 20u) | (((ImageWidth - 1u) & 3u) << 30u), ((ImageWidth - 1u) >> 2u) | ((ImageHeight - 1u) << 14u), 0xfacu | (Type2D << 28u)}, color);
        if (wait) device.WaitIdle();
        Require(Pending(view) != nullptr, "the storage image is not pending after its store");
    }

    void store(const float* view, const std::array<std::uint32_t, 4>& image, std::uint32_t value) const {
        const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(view));
        const auto code = reinterpret_cast<std::uintptr_t>(StoreCode.data());
        std::vector<std::uint32_t> userData(16, 0u);
        userData[4] = static_cast<std::uint32_t>(address >> 8u);
        userData[5] = static_cast<std::uint32_t>((address >> 40u) & 0xffu) | image[0];
        userData[6] = image[1];
        userData[7] = image[2];
        userData[8] = image[3];
        userData[12] = value;
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{code, std::as_bytes(std::span(StoreCode))}}};
        const ShaderRecompiler::ShaderComputeStageInfo compute{{ImageTexels, 1, 1}, 0u, {false, false, false}, false, 1};
        ShaderRecompiler::RecompileRequest request{
            {ShaderStage::Compute, code, StoreCode, 0, {}},
            {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
            device.Target(),
            {0, 0, 0, 128}
        };
        request.useCache = false;
        device.Dispatch(ShaderRecompiler::Recompile(request), 1, 1, 1, {}, code);
    }

    static std::shared_ptr<StorageTexture> Pending(const float* view) { return StorageTexture::FindPending(reinterpret_cast<std::uintptr_t>(view), ImageBytes); }

    void Save(const float* view, bool wait = true) const {
        static_cast<void>(AgcDriver::Graphics::FlushDepthPlanes(reinterpret_cast<std::uintptr_t>(view), PlaneBytes));
        if (wait) device.WaitIdle();
    }

    void SaveImage(const float* view, bool wait, std::size_t bytes = ImageBytes) const {
        static_cast<void>(StorageTexture::FlushPending(reinterpret_cast<std::uintptr_t>(view), bytes, nullptr, "test"));
        if (wait) device.WaitIdle();
    }

    std::size_t HeldIn(std::size_t unit, float value) const { return static_cast<std::size_t>(std::count(here + unit * UnitTexels, here + (unit + 1) * UnitTexels, value)); }

    std::size_t Held(float value, std::size_t texels = UnitTexels) const { return static_cast<std::size_t>(std::count(here, here + texels, value)); }
};

struct Report {
    std::string wrong;

    void Unchanged(const std::string& what, const Scene& scene, const std::vector<float>& memory) {
        std::size_t held = 0;
        for (std::size_t word = 0; word < UnitTexels; ++word) held += scene.here[word] == memory[word] ? 1u : 0u;
        Expect(what, held);
    }

    void Expect(const std::string& what, std::size_t held, std::size_t wanted = UnitTexels) {
        std::printf("%s: %zu of %zu words\n", what.c_str(), held, wanted);
        if (held != wanted) wrong += (wrong.empty() ? "" : "; ") + what + ": " + std::to_string(held) + " of " + std::to_string(wanted) + " words";
    }
};

void NewerPlaneStays(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    for (const bool stored : {false, true}) {
        for (const bool landed : {true, false}) {
            const auto name = [&](const char* older) { return std::string("newer depth") + (stored ? " of a plane stored before" : "") + " after an older " + older + (landed ? " in memory" : " on its way"); };
            const Scene planes(device, shaders, stored);
            planes.Draw(planes.there, Older);
            planes.Draw(planes.here, Newer);
            planes.Save(planes.there, landed);
            planes.Save(planes.here);
            report.Expect(name("plane"), planes.Held(Newer));

            const Scene image(device, shaders, stored);
            image.StoreImage(image.there);
            image.Draw(image.here, Newer);
            image.SaveImage(image.there, landed);
            image.Save(image.here);
            report.Expect(name("image"), image.Held(Newer));
        }
    }
}

void OthersStay(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    const Scene order(device, shaders);
    order.Draw(order.here, Older);
    order.Draw(order.there, Newer);
    order.Save(order.there);
    order.Save(order.here);
    report.Expect("newer plane of the other address", order.Held(Newer));

    const Scene loaded(device, shaders);
    loaded.Draw(loaded.there, Older);
    loaded.Draw(loaded.here, Newer);
    loaded.Save(loaded.there);
    std::fill_n(loaded.there, UnitTexels, Title);
    loaded.Draw(loaded.there, Older, VK_COMPARE_OP_EQUAL);
    loaded.Save(loaded.here);
    report.Expect("CPU write that the surface of the other address loaded", loaded.Held(Title));

    for (const bool before : {false, true}) {
        const Scene beside(device, shaders, !before);
        beside.StoreImage(beside.there);
        beside.Draw(beside.here, Newer);
        if (!before) beside.SaveImage(beside.there, true);
        std::fill_n(beside.there + UnitTexels / 2, UnitTexels / 2, Title);
        if (before) beside.SaveImage(beside.there, true);
        beside.Save(beside.here);
        report.Expect(std::string("CPU write beside an older image ") + (before ? "before" : "after") + " its save", beside.Held(Title), UnitTexels / 2);
    }

    for (const bool through : {false, true}) {
        const Scene cleared(device, shaders, false);
        cleared.Draw(cleared.there, Older);
        cleared.Draw(cleared.here, Newer);
        cleared.Save(cleared.there);
        auto* view = through ? cleared.there : cleared.here;
        if (!AgcDriver::GuestMemory::Watched(reinterpret_cast<std::uintptr_t>(cleared.here), PlaneBytes) || !AgcDriver::GuestMemory::Watched(reinterpret_cast<std::uintptr_t>(view), PlaneBytes)) continue;
        std::fill_n(view, UnitTexels, Older);
        cleared.Save(cleared.here);
        report.Expect(std::string("CPU clear to the older value through the ") + (through ? "other" : "same") + " address", cleared.Held(Older));
    }

    for (const bool other : {false, true}) {
        const Scene beside(device, shaders);
        beside.StoreImage(beside.there);
        beside.Draw(beside.here, Newer);
        auto* view = other ? beside.there : beside.here;
        if (!AgcDriver::GuestMemory::Watched(reinterpret_cast<std::uintptr_t>(beside.here), PlaneBytes) || !AgcDriver::GuestMemory::Watched(reinterpret_cast<std::uintptr_t>(view), PlaneBytes)) continue;
        std::fill_n(view + UnitTexels / 2, UnitTexels / 2, Before);
        beside.SaveImage(beside.there, true);
        const std::vector<float> memory(beside.here, beside.here + UnitTexels);
        beside.Save(beside.here);
        report.Unchanged(std::string("CPU write of the bytes already there through the ") + (other ? "other" : "same") + " address, beside an older image", beside, memory);
    }

    const Scene again(device, shaders, false);
    again.Draw(again.there, Older);
    again.Draw(again.here, Newer);
    again.Save(again.there);
    again.Save(again.here);
    again.Draw(again.here, Older);
    if (!AgcDriver::GuestMemory::Watched(reinterpret_cast<std::uintptr_t>(again.here), PlaneBytes)) return;
    std::fill_n(again.here, UnitTexels, Newer);
    again.Save(again.here);
    report.Expect("CPU write of the same bytes after another draw", again.Held(Newer));
}

void NewestClearStays(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    const auto htile = reinterpret_cast<std::uintptr_t>(Htile.data());
    Htile.fill(0xffffffffu);
    for (const bool metadata : {false, true}) {
        const Scene cleared(device, shaders);
        cleared.Draw(cleared.there, Older, VK_COMPARE_OP_ALWAYS, metadata ? htile : 0);
        cleared.Draw(cleared.here, Newer);
        if (metadata) AgcDriver::Graphics::NoteDepthMetadataFill(htile, HtileBytes, 0u);
        else AgcDriver::Graphics::NoteDepthMetadataFill(reinterpret_cast<std::uintptr_t>(cleared.there), PlaneBytes, std::bit_cast<std::uint32_t>(Title));
        cleared.Save(cleared.there);
        const std::vector<float> memory(cleared.here, cleared.here + UnitTexels);
        Require(memory[0] != Older && memory[0] != Newer, "the clear did not reach memory");
        cleared.Save(cleared.here);
        report.Unchanged(std::string("newest ") + (metadata ? "metadata clear" : "fill") + " of an older plane", cleared, memory);
    }

    for (const bool retired : {false, true}) {
        const Scene written(device, shaders);
        written.Draw(written.there, Older);
        written.Draw(written.here, Newer);
        written.StorePlane(written.there, Title);
        if (retired) AgcDriver::Graphics::RetireDepthSurfaces(device.Device(), reinterpret_cast<std::uintptr_t>(written.there), 1u);
        written.Save(written.there);
        written.SaveImage(written.there, true);
        const std::vector<float> memory(written.here, written.here + UnitTexels);
        Require(written.Held(Title) != 0, "the shader store did not reach memory");
        written.Save(written.here);
        report.Unchanged(std::string("newest shader store into an older plane") + (retired ? " that is retired" : ""), written, memory);
    }

    const Scene undone(device, shaders);
    undone.Draw(undone.there, Older, VK_COMPARE_OP_ALWAYS, htile);
    undone.Draw(undone.here, Newer);
    AgcDriver::Graphics::HtileFillNote note;
    static_cast<void>(AgcDriver::Graphics::NoteHtileDepthClear(htile, HtileBytes, HtileBytes, note));
    AgcDriver::Graphics::DropHtileFill(note);
    undone.Save(undone.here);
    undone.Save(undone.there);
    report.Expect("newer plane after a clear of the older one that did not run", undone.Held(Newer));
}

void NewestSaveStays(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    const Scene filled(device, shaders);
    filled.Draw(filled.there, Older);
    filled.Draw(filled.here, Newer);
    filled.Save(filled.there);
    filled.Draw(filled.there, Older);
    filled.Save(filled.there);
    AgcDriver::Graphics::NoteDepthMetadataFill(reinterpret_cast<std::uintptr_t>(filled.here), PlaneBytes, std::bit_cast<std::uint32_t>(Title));
    filled.Save(filled.here);
    report.Expect("newest fill of a plane after a newer save", filled.Held(Title));

    for (const bool same : {false, true}) {
        for (const bool wait : {true, false}) {
            const auto name = [&](const char* kind) { return std::string("newest ") + kind + (same ? " with the same bytes" : "") + " after an older one " + (wait ? "in memory" : "on its way"); };
            const Scene image(device, shaders);
            image.StoreImage(image.there);
            image.Draw(image.here, Newer);
            image.SaveImage(image.there, wait);
            image.StoreImage(image.there, same ? Half : One, wait);
            image.SaveImage(image.there, true);
            const std::vector<float> stored(image.here, image.here + UnitTexels);
            image.Save(image.here);
            report.Unchanged(name("image"), image, stored);

            const Scene drawn(device, shaders);
            drawn.StoreImage(drawn.there);
            drawn.Draw(drawn.here, Newer);
            drawn.SaveImage(drawn.there, wait);
            drawn.StoreImage(drawn.there, same ? Half : One, wait);
            drawn.SaveImage(drawn.there, wait);
            drawn.Draw(drawn.here, Newer);
            drawn.Save(drawn.here);
            report.Expect("newest depth after the " + name("image"), drawn.Held(Newer));

            const Scene planes(device, shaders);
            planes.Draw(planes.there, Older);
            planes.Draw(planes.here, Newer);
            planes.Save(planes.there, wait);
            planes.Draw(planes.there, same ? Older : Title);
            planes.Save(planes.there);
            planes.Save(planes.here);
            report.Expect(name("plane"), planes.Held(same ? Older : Title));
        }

        for (const bool saved : {false, true}) {
            for (const bool wait : {true, false}) {
                const Scene again(device, shaders, saved);
                again.Draw(again.there, Older);
                again.Draw(again.here, Newer);
                again.Save(again.there, wait);
                again.Draw(again.there, same ? Older : Title);
                again.Save(again.there, wait);
                again.Draw(again.here, Newer);
                again.Save(again.here);
                report.Expect(std::string("newest depth of a plane") + (saved ? " stored before" : "") + " after a newer save" + (same ? " with the same bytes " : " ") + (wait ? "in memory" : "on its way"), again.Held(Newer));
            }
        }
    }
}

void UnitsKeepTheirOrder(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    const Scene layers(device, shaders);
    const auto image = layers.StoreArray(layers.there);
    layers.Draw(layers.here, Newer);
    image->MarkSliceDirty(1);
    layers.SaveImage(layers.there, true, ArrayLayers * Block);
    layers.Save(layers.here);
    report.Expect("newer depth over the older layer of an image", layers.Held(Newer));

    const Scene part(device, shaders);
    part.Draw(part.here, Older);
    part.StoreImage(part.there);
    part.Draw(part.here, Newer, VK_COMPARE_OP_ALWAYS, 0, VkRect2D{{256, 0}, {128, 128}});
    part.SaveImage(part.there, true);
    const std::vector<float> memory(part.here, part.here + UnitTexels);
    part.Save(part.here);
    report.Unchanged("newer image over a part of the plane that the newest draw left out", part, memory);
    report.Expect("newest draw into another part of the plane", static_cast<std::size_t>(std::count(part.here + 2 * UnitTexels, part.here + 3 * UnitTexels, Newer)));
}

void PartsSurvive(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    constexpr VkRect2D ThirdUnit{{256, 0}, {128, 128}};
    for (const bool wait : {true, false}) {
        const auto name = [&](const char* what) { return std::string(what) + (wait ? "" : ", saves on their way"); };
        const Scene image(device, shaders);
        image.Draw(image.here, Newer);
        image.StoreImage(image.there, Half, wait);
        image.SaveImage(image.there, wait);
        image.Save(image.here);
        report.Expect(name("depth around the texels of a newer image"), image.Held(Newer), UnitTexels - ImageTexels);

        const Scene saved(device, shaders);
        saved.Draw(saved.here, Older);
        saved.Draw(saved.there, Newer);
        saved.Save(saved.there, wait);
        saved.Draw(saved.here, Title, VK_COMPARE_OP_ALWAYS, 0, VkRect2D{{0, 0}, {64, 64}});
        saved.Save(saved.here);
        report.Expect(name("newer plane, saved before, around a draw at the other address"), saved.HeldIn(0, Newer), UnitTexels - 64 * 64);

        for (const bool first : {false, true}) {
            const Scene planes(device, shaders);
            planes.Draw(planes.there, Older);
            planes.Draw(planes.here, Newer, VK_COMPARE_OP_ALWAYS, 0, ThirdUnit);
            planes.Save(first ? planes.here : planes.there, wait);
            planes.Save(first ? planes.there : planes.here);
            report.Expect(name(first ? "older plane beside a newer draw, newer saved first" : "older plane beside a newer draw"), planes.HeldIn(0, Older));
            report.Expect(name(first ? "newer draw beside an older plane, newer saved first" : "newer draw beside an older plane"), planes.HeldIn(2, Newer));
        }
    }

    for (const bool layered : {false, true}) {
        const Scene stored(device, shaders, false, 2);
        stored.Draw(stored.there, Older);
        stored.Draw(stored.here, Newer);
        stored.StorePlane(stored.there, Title, layered ? 1u : 0u);
        stored.Save(stored.there);
        stored.SaveImage(stored.there, true, 2 * PlaneBytes);
        report.Expect(std::string("newer depth around the texels of a shader store into ") + (layered ? "an older plane and the slice behind it" : "an older plane"), stored.HeldIn(0, Newer), UnitTexels - static_cast<std::size_t>(std::count(stored.here, stored.here + UnitTexels, Title)));
        Require(std::count(stored.here, stored.here + 2 * PlaneBytes / sizeof(float), Title) == ImageTexels, "the shader store did not reach memory");
    }

    for (const bool image : {false, true}) {
        const Scene fresh(device, shaders, false);
        if (image) fresh.StoreImage(fresh.there);
        else fresh.Draw(fresh.there, Older);
        fresh.Draw(fresh.here, Newer, VK_COMPARE_OP_ALWAYS, 0, ThirdUnit);
        const std::vector<float> memory(fresh.there, fresh.there + UnitTexels);
        fresh.Save(fresh.here);
        report.Unchanged(std::string("older ") + (image ? "image" : "plane") + " beside the first draw at the other address", fresh, memory);
        report.Expect(std::string("first draw at the other address of an ") + (image ? "image" : "plane"), fresh.HeldIn(2, Newer));
    }

    for (const bool saved : {false, true}) {
        const Scene units(device, shaders);
        units.Draw(units.here, Newer);
        units.StoreImage(units.there);
        if (saved) units.SaveImage(units.there, true);
        units.Draw(units.here, Title, VK_COMPARE_OP_ALWAYS, 0, ThirdUnit);
        units.Save(units.here);
        report.Expect(std::string("units of a newer plane beside a smaller image") + (saved ? " in memory" : ""), units.HeldIn(1, Newer));
        report.Expect(std::string("newest draw beside a smaller image") + (saved ? " in memory" : ""), units.HeldIn(2, Title));
    }

    const Scene held(device, shaders);
    held.StoreImage(held.here);
    held.SaveImage(held.here, true);
    held.Draw(held.there, Newer);
    held.StoreImage(held.here, One);
    held.SaveImage(held.here, true);
    report.Expect("newer plane around the texels of an image that the other address kept", held.Held(Newer), UnitTexels - ImageTexels);

    const Scene discarded(device, shaders);
    discarded.Draw(discarded.here, Newer);
    Require(AgcDriver::Graphics::DiscardFilledDepthPlanes(reinterpret_cast<std::uintptr_t>(discarded.here), PlaneBytes, std::bit_cast<std::uint32_t>(Title)) == 1, "a fill does not discard the plane under it");
    Require(!AgcDriver::Graphics::DepthPlanesStaleOver(reinterpret_cast<std::uintptr_t>(discarded.here), PlaneBytes), "a plane that a fill discards is still to be saved");

    const Scene taken(device, shaders, false);
    taken.StorePlane(taken.here, Title);
    taken.SaveImage(taken.here, true, PlaneBytes);
    taken.Draw(taken.there, Older);
    taken.Draw(taken.here, Newer, VK_COMPARE_OP_ALWAYS, 0, ThirdUnit);
    taken.Save(taken.there);
    taken.Save(taken.here);
    report.Expect("older plane under the first draw over a storage image", taken.HeldIn(0, Older));
    report.Expect("first draw over a storage image", taken.HeldIn(2, Newer));

    std::int64_t physical = 0;
    Require(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, PlaneBytes, Block, 0, &physical) == 0, "cannot allocate the direct memory");
    const std::span tiledColors(reinterpret_cast<std::uint32_t*>(MapView(physical)), PlaneBytes / 4u);
    enum class Between { Nothing, Fill, Store, Draw };
    ShaderRecompiler::RecompileResult vertex;
    vertex.spirv = std::vector<std::uint32_t>(std::begin(COVER_VERT_SPV), std::end(COVER_VERT_SPV));
    vertex.variantId = 1;
    ShaderRecompiler::RecompileResult pixel;
    pixel.spirv = std::vector<std::uint32_t>(std::begin(COVER_FRAG_SPV), std::end(COVER_FRAG_SPV));
    pixel.variantId = 2;
    const std::array<AgcDriver::Graphics::CompiledShader, 2> stages{{{ShaderStage::Vertex, &vertex, 0}, {ShaderStage::Fragment, &pixel, 0}}};
    for (const auto& [pass, write] : {std::pair{true, true}, {false, true}, {true, false}, {false, false}}) {
        for (const auto between : {Between::Nothing, Between::Fill, Between::Store, Between::Draw}) {
            using AgcDriver::Graphics::TargetMemoEvent;
            const Scene reused(device, shaders);
            reused.Draw(reused.there, Older);
            const Surface surface{reinterpret_cast<std::uintptr_t>(reused.here), 0, 0, false, VK_FORMAT_D32_SFLOAT, 0, 0, AgcDriver::Graphics::XorSwizzleMode(AgcDriver::Graphics::TextureTileMode::kZ64KBX)};
            const DrawOptions options{.depthWrite = write, .depthCompare = write ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_EQUAL, .minDepth = write ? Newer : Title, .maxDepth = write ? Newer : Title, .scissor = ThirdUnit};
            auto state = DepthFastClearHarness::TargetState(surface, options, PlaneExtent, Colors);
            AgcDriver::GuestMemory::Write(reinterpret_cast<std::uintptr_t>(tiledColors.data()), std::vector<std::byte>(tiledColors.size_bytes()));
            if (write) {
                state.hasColorTarget = false;
                state.color = {};
                state.colors.clear();
                state.blends.clear();
            } else {
                auto& color = state.color;
                color.address = color.surfaceAddress = reinterpret_cast<std::uintptr_t>(tiledColors.data());
                color.bytes = AgcDriver::Graphics::ColorTargetLayout(PlaneExtent.width, PlaneExtent.height, AgcDriver::Graphics::ColorTileMode::RenderTarget, 4).Bytes();
                color.tileMode = AgcDriver::Graphics::ColorTileMode::RenderTarget;
                color.elementBytes = 4;
                color.surfaceExtent = PlaneExtent;
                Require(color.bytes <= tiledColors.size_bytes(), "the color target does not fit");
                state.colors = {color};
            }
            AgcDriver::GuestMemory::MarkProofThread();
            AgcDriver::GuestMemory::BumpCollectEpoch();
            std::shared_ptr<const AgcDriver::DrawRecipe> recipe;
            const auto repeat = [&] {
                std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
                return device.DrawFromRecipe(state, DepthFastClearHarness::DrawTriangles(), stages, {}, recipe) == AgcDriver::RecipeOutcome::Recorded;
            };
            {
                std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
                for (int attempt = 0; attempt < 3 && recipe == nullptr; ++attempt) device.Draw(state, DepthFastClearHarness::DrawTriangles(), stages, {}, &recipe);
            }
            Require(recipe != nullptr, "the depth draw has no recipe");
            for (int draw = 0; draw < 3; ++draw) Require(repeat(), "the depth draw does not repeat");
            if (between == Between::Fill) AgcDriver::Graphics::NoteDepthMetadataFill(reinterpret_cast<std::uintptr_t>(reused.there), PlaneBytes, std::bit_cast<std::uint32_t>(Title));
            if (between == Between::Store) reused.StoreImage(reused.there, Half, false);
            if (between == Between::Draw) reused.Draw(reused.there, Title);
            if (!pass) static_cast<void>(AgcDriver::Graphics::Recorder::Active()->Commands());
            const auto bound = AgcDriver::Graphics::TargetMemoEvents(TargetMemoEvent::DepthFallback);
            const auto hit = AgcDriver::Graphics::TargetMemoEvents(TargetMemoEvent::DepthHit);
            const bool repeated = repeat();
            if (!repeated) {
                std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
                device.Draw(state, DepthFastClearHarness::DrawTriangles(), stages);
            }
            const char* const what = between == Between::Nothing ? "nothing" : between == Between::Fill ? "a fill of the other plane" : between == Between::Store ? "an image store" : "a draw into the other plane";
            std::printf("the depth view is %s: %s, after %s\n", AgcDriver::Graphics::TargetMemoEvents(TargetMemoEvent::DepthFallback) != bound ? "bound again" : AgcDriver::Graphics::TargetMemoEvents(TargetMemoEvent::DepthHit) != hit ? "reused by the target memo" : "reused in the pass", pass ? write ? "same pass" : "same pass, read only" : write ? "new pass" : "new pass, read only", what);
            device.WaitIdle();
            const float around = between == Between::Fill || between == Between::Draw ? Title : Older;
            reused.Save(reused.there);
            reused.SaveImage(reused.there, true);
            reused.Save(reused.here);
            if (write) {
                report.Expect(std::string("repeated draw after ") + what, reused.HeldIn(2, Newer));
                report.Expect(std::string("texels beside a repeated draw after ") + what, reused.HeldIn(0, around), between == Between::Store ? UnitTexels - ImageTexels : UnitTexels);
            } else {
                static_cast<void>(StorageTexture::FlushPending(state.color.address, state.color.bytes, nullptr, "test"));
                device.WaitIdle();
                const auto covered = static_cast<std::size_t>(std::ranges::count(tiledColors, ~0u));
                report.Expect(std::string("texels where a repeated draw does not find the depth of the other plane after ") + what, UnitTexels - covered, around == Title ? 0 : UnitTexels);
            }
        }
    }
}

void StencilsStayApart(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    for (const bool landed : {true, false}) {
        const Scene depths(device, shaders, false, 2);
        const Scene stencils(device, shaders, false);
        auto* held = reinterpret_cast<std::uint8_t*>(stencils.here);
        std::fill(held, held + PlaneBytes, std::uint8_t{0});
        const auto draw = [&](const float* depth, const float* stencil, std::uint32_t value) {
            const Surface surface{reinterpret_cast<std::uintptr_t>(depth), reinterpret_cast<std::uintptr_t>(stencil), 0, false, VK_FORMAT_D32_SFLOAT_S8_UINT, 0, 0, AgcDriver::Graphics::XorSwizzleMode(AgcDriver::Graphics::TextureTileMode::kZ64KBX)};
            const DrawOptions options{.depthWrite = true, .depthCompare = VK_COMPARE_OP_ALWAYS, .stencilTest = true, .stencil = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, value}};
            Require(DepthFastClearHarness::Draw(device, shaders, surface, options, PlaneExtent, Colors) == PlaneTexels, "a stencil draw did not cover the plane");
        };
        draw(depths.here, stencils.there, 1);
        draw(depths.here + PlaneBytes / sizeof(float), stencils.here, 2);
        stencils.Save(stencils.here, landed);
        device.WaitIdle();
        report.Expect(std::string("stencil saved at its own address") + (landed ? "" : " without a wait"), static_cast<std::size_t>(std::count(held, held + PlaneBytes, std::uint8_t{2})), PlaneTexels);
    }
}

void ReadingKeepsTheNotice(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    for (const bool read : {false, true}) {
        const Scene planes(device, shaders);
        planes.Draw(planes.there, Older);
        planes.Draw(planes.here, Newer);
        planes.Save(planes.there);
        planes.Draw(planes.there, Title);
        planes.Save(planes.there);
        if (read) static_cast<void>(AgcDriver::Graphics::ReadHostDepthPlanes([](std::uint64_t, std::span<const std::byte>) {}));
        planes.Save(planes.here);
        report.Expect(std::string("newest plane") + (read ? " after the depth planes were read" : ""), planes.Held(Title));
    }
}

void KeptViewsAreAsked(AgcDriver::VulkanDevice& device, const DepthFastClearHarness::Shaders& shaders, Report& report) {
    const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(device);
    const auto swizzle = AgcDriver::Graphics::XorSwizzleMode(AgcDriver::Graphics::TextureTileMode::kZ64KBX);
    for (const bool fill : {false, true}) {
        const Scene kept(device, shaders);
        const auto address = reinterpret_cast<std::uintptr_t>(kept.here);
        const std::array<std::uint32_t, 8> words{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Format32Float << 20u) | (((PlaneExtent.width - 1u) & 3u) << 30u), ((PlaneExtent.width - 1u) >> 2u) | ((PlaneExtent.height - 1u) << 14u), 0x204u | (swizzle << 20u) | (Type2D << 28u), 0, 0, 0, 0};
        const auto resource = AgcDriver::Graphics::DecodeTextureResource(words);
        if (fill) kept.Draw(kept.there, Before);
        kept.Draw(kept.here, Older);
        const auto texture = AgcDriver::Graphics::DepthSurfaceTexture(context, words, resource, {});
        const auto holds = [&] { return AgcDriver::Graphics::DepthSurfaceHolds(context, resource, texture.get()); };
        Require(texture != nullptr && holds(), "the depth view is not kept");
        const std::string what = fill ? "fill" : "draw";
        for (const bool again : {false, true}) {
            if (fill) AgcDriver::Graphics::NoteDepthMetadataFill(reinterpret_cast<std::uintptr_t>(kept.there), PlaneBytes, std::bit_cast<std::uint32_t>(again ? Newer : Title));
            else kept.Draw(kept.there, again ? Newer : Title);
            report.Expect(std::string("sampled view kept after ") + (again ? "another " : "") + what + " at the other address", holds() ? 1 : 0, 0);
            Require(AgcDriver::Graphics::DepthSurfaceTexture(context, words, resource, {}) == texture, "the depth plane has another view");
            report.Expect(std::string("sampled view kept once it is loaded after ") + (again ? "another " : "") + what, holds() ? 1 : 0, 1);
        }
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto shaders = DepthFastClearHarness::Compile(*device);
        Report report;
        NewerPlaneStays(*device, shaders, report);
        OthersStay(*device, shaders, report);
        NewestClearStays(*device, shaders, report);
        NewestSaveStays(*device, shaders, report);
        UnitsKeepTheirOrder(*device, shaders, report);
        ReadingKeepsTheNotice(*device, shaders, report);
        StencilsStayApart(*device, shaders, report);
        PartsSurvive(*device, shaders, report);
        KeptViewsAreAsked(*device, shaders, report);
        Require(report.wrong.empty(), report.wrong);
        std::cout << "depth older saves tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
