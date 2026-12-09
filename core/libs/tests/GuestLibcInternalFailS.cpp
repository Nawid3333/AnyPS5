#include "prx/libSceLibcInternal/libSceLibcInternal.hpp"
#include "prx/libc/include/Api.hpp"
#include "prx/libc/include/general/VabiMacros.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>
#include <string_view>

namespace {

constexpr int Erange = 34;
constexpr std::string_view BadMessage = "constraint handler: bad message";
constexpr std::string_view Fault = "faults on";

struct Call {
    const char* message = nullptr;
    void* pointer = reinterpret_cast<void*>(std::uintptr_t{1});
    int error = 0;
    int count = 0;
};

Call recorded;

void APS5_VABI Record(const char* message, void* pointer, int error) {
    recorded.message = message;
    recorded.pointer = pointer;
    recorded.error = error;
    ++recorded.count;
}

void Require(bool condition, std::source_location location = std::source_location::current()) {
    if (condition) return;
    std::fprintf(stderr, "libc internal _Fail_s check failed at line %u\n", location.line());
    std::abort();
}

void RequireCall(const char* message, std::size_t size, const char* expected) {
    recorded = {};
    Require(_Fail_s_nid_postfix(message, size) == Erange);
    Require(recorded.count == 1 && recorded.message == expected && recorded.pointer == nullptr && recorded.error == Erange);
}

void RequireBadMessage(const char* message, std::size_t size) {
    recorded = {};
    Require(_Fail_s_nid_postfix(message, size) == Erange);
    Require(recorded.count == 1 && recorded.message != nullptr && recorded.message != message && recorded.message == BadMessage);
    Require(recorded.pointer == nullptr && recorded.error == Erange);
}

}

int main() {
    set_constraint_handler_s_nid_postfix(reinterpret_cast<void*>(Record));
    const char text[] = "bounds";
    RequireCall(text, sizeof(text), text);
    RequireCall(text, sizeof(text) - 1, text);
    RequireCall(text, 64, text);
    const char empty[] = "";
    RequireCall(empty, 0, empty);
    const char longer[] = "abcd";
    RequireBadMessage(longer, 3);
    RequireCall(longer, 4, longer);
    RequireBadMessage(text, 0);
    RequireBadMessage(nullptr, 8);
    RequireBadMessage(nullptr, 0);
    bool faulted = false;
    try {
        static_cast<void>(_Fail_s_nid_postfix(reinterpret_cast<const char*>(std::uintptr_t{0x10}), 8));
    } catch (const std::runtime_error& error) {
        faulted = std::string_view(error.what()).find(Fault) != std::string_view::npos;
    }
    Require(faulted);
    return 0;
}
