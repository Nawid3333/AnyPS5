#include "prx/libSceAgcDriver/Execution/include/GuestGpuClock.hpp"
#include <cstdio>
#include <stdexcept>

namespace {

using AgcDriver::GuestGpuClock;

constexpr std::uint64_t Ms = 1000000;

void Check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

struct Title {
    GuestGpuClock clock;
    std::uint64_t now = 1000 * Ms;
    std::uint64_t frames = 0;
    double busyMs = 0;

    std::uint64_t Frame(std::uint64_t spanMs, double cardMs) {
        const auto begin = clock.Nanos(now + Ms);
        now += spanMs * Ms;
        const auto end = clock.Nanos(now);
        Check(end >= begin && end <= now, "the clock ran backwards or ahead of the host");
        ++frames;
        busyMs += cardMs;
        clock.FrameEnds(now, frames, busyMs);
        Check(clock.Nanos(now) == now, "the clock did not return to the host's time at the flip");
        return end - begin;
    }
};

void SlowWorker() {
    Title title;
    std::uint64_t last = 0;
    for (int frame = 0; frame < 20; ++frame) last = title.Frame(200, 10);
    Check(last > 9 * Ms && last < 11 * Ms, "a frame of 10 ms on the card was not reported as 10 ms");
}

void SlowCard() {
    Title title;
    std::uint64_t last = 0;
    for (int frame = 0; frame < 20; ++frame) last = title.Frame(50, 60);
    Check(last == 49 * Ms, "a frame that the card limits changed its length");
}

void StalledFrame() {
    Title title;
    for (int frame = 0; frame < 20; ++frame) title.Frame(200, 10);
    const auto stalled = title.Frame(6000, 10);
    Check(stalled >= 20 * Ms && stalled < 25 * Ms, "a stall of the worker was reported as the card's time, or the clock stopped in it");
    const auto next = title.Frame(200, 10);
    Check(next > 0 && next < 11 * Ms, "the frame after a stall is not a short one");
}

void SlowerScene() {
    Title title;
    for (int frame = 0; frame < 20; ++frame) title.Frame(200, 10);
    std::uint64_t last = 0;
    for (int frame = 0; frame < 9; ++frame) last = title.Frame(200, 80);
    Check(last > 78 * Ms && last < 82 * Ms, "a slower scene was not reported after eight frames");
}

void LateFlip() {
    Title title;
    for (int frame = 0; frame < 20; ++frame) title.Frame(50, 60);
    const auto other = title.clock.Nanos(title.now + 103 * Ms);
    for (int frame = 0; frame < 9; ++frame) {
        title.now += 11 * Ms;
        title.busyMs += 1;
        title.clock.FrameEnds(title.now, ++title.frames, title.busyMs);
        Check(title.clock.Nanos(title.now) >= other, "a flip that was sampled earlier set the clock back");
    }
}

void DroppedPresents() {
    Title title;
    std::uint64_t last = 0;
    for (int frame = 0; frame < 40; ++frame) {
        const auto begin = title.clock.Nanos(title.now);
        title.now += 100 * Ms;
        last = title.clock.Nanos(title.now) - begin;
        title.busyMs += 4;
        if (frame % 2 == 1) title.frames += 1;
        title.clock.FrameEnds(title.now, title.frames, title.busyMs);
    }
    Check(last > 3 * Ms && last < 5 * Ms, "two flips in one present doubled the card's time");
}

void NothingMeasured() {
    Title title;
    Check(title.clock.Nanos(5 * Ms) == 5 * Ms, "the clock differs from the host's before the first flip");
    for (int frame = 0; frame < 20; ++frame) {
        title.now += 40 * Ms;
        title.clock.FrameEnds(title.now, 0, 0);
    }
    Check(title.clock.Nanos(title.now + 7 * Ms) == title.now + 7 * Ms, "the clock changed without a measured frame");
}

void CardWithoutWork() {
    Title title;
    for (int frame = 0; frame < 20; ++frame) title.Frame(64, 0);
    Check(title.clock.Nanos(title.now + 64 * Ms) == title.now + Ms, "the clock stands still when the card had nothing to do");
}

}

int main() {
    try {
        SlowWorker();
        SlowCard();
        StalledFrame();
        SlowerScene();
        LateFlip();
        DroppedPresents();
        NothingMeasured();
        CardWithoutWork();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("guest GPU clock: all checks passed");
    return 0;
}
