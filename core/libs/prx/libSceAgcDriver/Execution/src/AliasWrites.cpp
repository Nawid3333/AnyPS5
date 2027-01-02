#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libkernel/include/Api.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace AgcDriver::GuestMemory {

namespace {

constexpr std::size_t WriteBlockBytes = 65536;

}

std::vector<DirectMemoryAlias> OtherAddresses(std::uint64_t address, std::size_t bytes) {
    if (!AliasTracking() || bytes == 0) return {};
    std::array<DirectMemoryAlias, 8> few;
    auto count = DirectMemoryAliases_nid_postfix(static_cast<std::uintptr_t>(address), bytes, few.data(), few.size());
    if (count <= few.size()) return {few.begin(), few.begin() + static_cast<std::ptrdiff_t>(count)};
    std::vector<DirectMemoryAlias> aliases;
    while (count > aliases.size()) {
        aliases.resize(count);
        count = DirectMemoryAliases_nid_postfix(static_cast<std::uintptr_t>(address), bytes, aliases.data(), aliases.size());
    }
    aliases.resize(count);
    return aliases;
}

void AliasWrittenRanges(std::uint64_t address, std::size_t bytes, std::uint64_t generation, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    if (generation == 0) return;
    for (const auto& alias : OtherAddresses(address, bytes)) {
        for (std::size_t offset = 0; offset < alias.bytes;) {
            const auto at = alias.alias + offset;
            const auto length = std::min<std::size_t>(alias.bytes - offset, WriteBlockBytes - at % WriteBlockBytes);
            if (WrittenBesidesImageSavesSince(at, length, generation)) {
                const auto begin = static_cast<std::uint64_t>(alias.address) + offset;
                if (!ranges.empty() && ranges.back().second == begin) ranges.back().second = begin + length;
                else ranges.emplace_back(begin, begin + length);
            }
            offset += length;
        }
    }
}

}
