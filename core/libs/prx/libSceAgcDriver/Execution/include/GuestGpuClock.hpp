#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_GUESTGPUCLOCK_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_GUESTGPUCLOCK_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <utility>

namespace AgcDriver {

class GuestGpuClock {
public:
    static constexpr std::size_t MeasuredFrames = 8;
    static constexpr double LeastShare = 1.0 / 64;
    static constexpr double LongestFrame = 2;

    void FrameEnds(std::uint64_t nowNanos, std::uint64_t settledFrames, double settledBusyMs) {
        std::lock_guard lock(mutex);
        auto& oldest = marks[flips % MeasuredFrames];
        if (flips >= MeasuredFrames && settledFrames >= oldest.frames + MeasuredFrames / 2 && nowNanos > oldest.nanos) {
            const double busyNanos = (settledBusyMs - oldest.busyMs) * 1e6;
            const double hostNanos = static_cast<double>(nowNanos - oldest.nanos);
            share = std::clamp(busyNanos / hostNanos, LeastShare, 1.0);
            longest = LongestFrame * std::max(busyNanos, LeastShare * hostNanos) / MeasuredFrames;
        }
        oldest = {nowNanos, settledFrames, settledBusyMs};
        ++flips;
        frameStart = std::max({frameStart, nowNanos, last});
    }

    std::uint64_t Nanos(std::uint64_t nowNanos) {
        std::lock_guard lock(mutex);
        if (longest == 0) return last = std::max(last, nowNanos);
        if (nowNanos <= frameStart) return last = frameStart;
        auto passed = static_cast<double>(nowNanos - frameStart) * share;
        if (passed > longest) passed = longest + (passed - longest) * LeastShare;
        return last = std::max(last, frameStart + static_cast<std::uint64_t>(passed));
    }

    std::pair<double, double> ShareAndCardMs() {
        std::lock_guard lock(mutex);
        return {share, longest / LongestFrame / 1e6};
    }

    static GuestGpuClock& Instance() {
        static GuestGpuClock clock;
        return clock;
    }

    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("APS5_GPU_CLOCK_FROM_BUSY_TIME");
            return value != nullptr && std::string_view(value) == "1";
        }();
        return enabled;
    }

    static std::uint64_t HostNanos() {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static std::uint64_t Now() {
        const auto now = HostNanos();
        return Enabled() ? Instance().Nanos(now) : now;
    }

private:
    struct Mark {
        std::uint64_t nanos = 0;
        std::uint64_t frames = 0;
        double busyMs = 0;
    };

    std::mutex mutex;
    std::array<Mark, MeasuredFrames> marks{};
    std::uint64_t flips = 0;
    std::uint64_t frameStart = 0;
    std::uint64_t last = 0;
    double share = 1;
    double longest = 0;
};

void NoteFlipOnGuestGpuClock();

}

#endif
