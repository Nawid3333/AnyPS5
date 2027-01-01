"""Sums up what each GPU pass of a frame capture writes, and compares two captures pass by pass.

`record` replays a capture and writes one line per pass: the memory areas the pass changed, how many 32-bit words of each,
the share of them that is zero or not finite, and the typical size of the values. `compare` takes two such records, for
example of a black and of a normal picture, and names the passes whose results are of another kind. A record holds pass
numbers, hashes of shader code, addresses, render target formats, counts and averages, and no image, shader or file of the title.
"""

import argparse
import array
import bisect
import collections
import difflib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import sys
import tempfile

from frame_replay_against_cpu import device, start, stop

RECORD_MARK = 0x5041535342595445
END_MARK = 0x5041535353454E44
HEADER = struct.Struct("<4Q")
SAMPLES = 2048
RUN_SAMPLES = 20000
AREA_GAP = 1 << 16
AREAS = 24
FEW_WORDS = 64
COLOR_BASE, COLOR_INFO, COLOR_KEYS, COLOR_STEP = 0x318, 0x31C, 0x325, 15
COLOR_BASE_HIGH, COLOR_KEYS_HIGH = 0x390, 0x3A8
DEPTH_PLANES = (("depth", 0x014, 0x01C), ("stencil", 0x015, 0x01D), ("depth keys", 0x005, 0x01E))
COLOR_FORMATS = {1: "8", 2: "16", 3: "8_8", 4: "32", 5: "16_16", 6: "10_11_11", 7: "11_11_10", 8: "10_10_10_2", 9: "2_10_10_10",
                 10: "8_8_8_8", 11: "32_32", 12: "16_16_16_16", 14: "32_32_32_32"}
NUMBER_TYPES = {0: "unorm", 1: "snorm", 4: "uint", 5: "sint", 6: "srgb", 7: "float"}
HALF_FORMATS = ("16_float", "16_16_float", "16_16_16_16_float")
WORD_FORMATS = ("32_float", "32_32_float", "32_32_32_32_float", "depth")
PACKED_FORMATS = ("10_11_11_float", "11_11_10_float")


def read_exactly(stream, size):
    data = bytearray(size)
    view = memoryview(data)
    done = 0
    while done < size:
        count = stream.readinto(view[done:])
        if not count:
            raise ValueError("the replay ended inside a pass")
        done += count
    return data


def passes_of(stream):
    while True:
        try:
            mark, letters, runs, size = HEADER.unpack(read_exactly(stream, HEADER.size))
        except ValueError:
            raise ValueError("the replay ended without its end mark") from None
        if mark == END_MARK:
            return
        if mark != RECORD_MARK:
            raise ValueError("this is no stream of pass bytes")
        name = read_exactly(stream, letters).decode("ascii")
        pairs = array.array("Q", bytes(read_exactly(stream, runs * 16)))
        yield name, pairs[0::2], pairs[1::2], read_exactly(stream, size)


def areas(addresses, before):
    """First word and word count of each area: runs less than AREA_GAP apart are one. Of many runs only some are looked at."""
    stride = len(addresses) // RUN_SAMPLES + 1
    firsts = []
    reached = None
    for index in range(0, len(addresses), stride):
        if reached is None or not 0 <= addresses[index] - reached <= AREA_GAP * stride:
            firsts.append(before[index])
        tail = min(index + stride, len(addresses)) - 1
        reached = addresses[tail] + 4 * (before[tail + 1] - before[tail])
    return [(first, last - first) for first, last in zip(firsts, firsts[1:] + [before[-1]])]


def sampled(addresses, sizes, data):
    """(words, sample addresses, sample words) of the largest areas a pass changed."""
    words = memoryview(data).cast("I")
    before = array.array("Q", itertools.accumulate((size // 4 for size in sizes), initial=0))
    found = []
    for first, count in sorted(areas(addresses, before), key=lambda area: -area[1])[:AREAS]:
        places = range(first, first + count, count // SAMPLES + 1)
        runs = [bisect.bisect_right(before, place) - 1 for place in places]
        found.append((count, array.array("Q", (addresses[run] + 4 * (place - before[run]) for run, place in zip(runs, places))),
                      array.array("I", (words[place] for place in places))))
    return len(words), found


def address(registers, low, high):
    return registers.get(low, 0) << 8 | (registers.get(high, 0) & 0xFF) << 40


def target_bases(targets):
    registers = dict(targets)
    bases = []
    for slot in range(8):
        base = address(registers, COLOR_BASE + COLOR_STEP * slot, COLOR_BASE_HIGH + slot)
        if not base:
            continue
        info = registers.get(COLOR_INFO + COLOR_STEP * slot, 0)
        layout, number = info >> 2 & 0x1F, info >> 8 & 7
        bases.append((base, f"color {slot}", f"{COLOR_FORMATS.get(layout, layout)}_{NUMBER_TYPES.get(number, number)}"))
        keys = address(registers, COLOR_KEYS + COLOR_STEP * slot, COLOR_KEYS_HIGH + slot)
        if keys:
            bases.append((keys, f"color {slot} keys", "keys"))
    for name, low, high in DEPTH_PLANES:
        base = address(registers, low, high)
        if base:
            bases.append((base, name, name))
    return sorted(bases)


def packed(words):
    values = []
    for word in words:
        for shift, mantissa in ((0, 6), (11, 6), (22, 5)):
            bits = word >> shift & (1 << mantissa + 5) - 1
            exponent, fraction = bits >> mantissa, bits & (1 << mantissa) - 1
            if exponent == 31:
                values.append(math.inf)
            else:
                values.append((fraction / (1 << mantissa) + (exponent != 0)) * 2.0 ** (max(exponent, 1) - 15))
    return values


def numbers(words, kind):
    if kind == "packed":
        return packed(words)
    data = array.array("I", words).tobytes()
    return struct.unpack(f"<{len(data) // 2}e", data) if kind == "half" else struct.unpack(f"<{len(data) // 4}f", data)


def spread(words, kind):
    values = numbers(words, kind)
    sizes = [abs(value) for value in values if math.isfinite(value) and value != 0]
    found = {"not_finite": round(sum(not math.isfinite(value) for value in values) / len(values), 4)}
    if sizes:
        found["median"] = float(f"{statistics.median_low(sizes):.2g}")
    return found


def describe(words, form):
    found = {"zero": round(sum(word == 0 for word in words) / len(words), 4)}
    for kind, forms in (("half", HALF_FORMATS), ("word", WORD_FORMATS), ("packed", PACKED_FORMATS)):
        if form in forms:
            return found | spread(words, kind)
    if form == "unknown":
        return found | {"as_half": spread(words, "half"), "as_word": spread(words, "word")}
    return found


def summarize(samples, targets):
    total, found = samples
    bases = target_bases(targets)
    starts = [base for base, _, _ in bases]
    listed = []
    for count, addresses, words in found:
        parts = collections.defaultdict(list)
        for index, place in enumerate(addresses):
            parts[bisect.bisect_right(starts, place) - 1].append(index)
        for base, indices in sorted(parts.items()):
            name, form = bases[base][1:] if base >= 0 else ("memory", "unknown")
            listed.append({"area": name, "format": form, "address": addresses[indices[0]], "words": round(count * len(indices) / len(words))}
                          | describe([words[index] for index in indices], form))
    return {"words": total, "areas": listed}


def read_entries(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def joined(entries, samples):
    for entry in entries:
        if entry["kind"] in ("start", "end", "cpu"):
            continue
        if entry["pass"] not in samples:
            raise ValueError(f"the replay sent no bytes of pass {entry['pass']}")
        kept = {key: entry[key] for key in ("pass", "kind", "frame", "work", "empty", "skipped") if key in entry}
        kept["programs"] = sorted({(program["stage"], program.get("hash", "unknown")) for program in entry.get("programs", [])})
        yield kept | summarize(samples[entry["pass"]], entry.get("targets", []))


def record(replay, capture, out):
    work = Path(tempfile.mkdtemp(prefix="anyps5-values-"))
    reading, writing = os.pipe()
    replayed = None
    try:
        replayed = start(replay, capture, work / "passes", "--pass-bytes", writing, dict(os.environ))
        os.close(writing)
        writing = None
        try:
            with open(reading, "rb", buffering=1 << 20) as stream:
                reading = None
                samples = {name: sampled(addresses, sizes, data) for name, addresses, sizes, data in passes_of(stream)}
        except ValueError as error:
            replayed.wait()
            raise RuntimeError(f"{error}: {last_lines(work / 'passes.log')}") from error
        if code := replayed.wait():
            raise RuntimeError(f"the replay failed (exit {code}): {last_lines(work / 'passes.log')}")
        lines = [{"kind": "values", "version": 1, "device": device(work / "passes.log")}, *joined(read_entries(work / "passes" / "passes.jsonl"), samples)]
        with open(out, "x", encoding="utf-8", newline="\n") as file:
            file.writelines(json.dumps(line, separators=(",", ":")) + "\n" for line in lines)
        return len(lines) - 1
    finally:
        if replayed is not None:
            stop(replayed)
        for descriptor in (reading, writing):
            if descriptor is not None:
                os.close(descriptor)
        shutil.rmtree(work, ignore_errors=True)


def last_lines(log):
    return " | ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:])


def read_record(path):
    head, *passes = read_entries(path)
    if head.get("kind") != "values" or head.get("version") != 1:
        raise ValueError(f"{path} is no record of this script")
    return passes


def key(entry):
    return entry["kind"], tuple(tuple(program) for program in entry["programs"])


def pairs_of(first, second):
    """Passes of two records with the same kind and shaders, in the same order on their queue."""
    lanes = [collections.defaultdict(list), collections.defaultdict(list)]
    for lane, passes in zip(lanes, (first, second)):
        for entry in passes:
            lane[entry["pass"].split(".")[0]].append(entry)
    matched = {}
    for queue, passes in lanes[0].items():
        others = lanes[1].get(queue, [])
        for block in difflib.SequenceMatcher(None, [key(entry) for entry in passes], [key(entry) for entry in others], autojunk=False).get_matching_blocks():
            matched.update({passes[block.a + step]["pass"]: others[block.b + step] for step in range(block.size)})
    return [(entry, matched.get(entry["pass"])) for entry in first]


def same_area(entry, other):
    named = {area["area"]: area for area in reversed(other["areas"]) if area["area"] != "memory"}
    plain = [area for area in other["areas"] if area["area"] == "memory"]
    for area in entry["areas"]:
        if area["area"] != "memory":
            yield area, named.pop(area["area"], None)
        else:
            yield area, plain.pop(0) if plain else None
    for area in [*named.values(), *plain]:
        yield None, area


def contrast(area, other, large=1024, smallest=1e-30):
    """Why two areas are of another kind, or nothing. A few words may be one number for the whole picture, such as its exposure."""
    words = [part["words"] if part else 0 for part in (area, other)]
    if 16 * min(words) < max(words):
        return ["words"] if max(words) >= large else []
    found = ["zero"] if max(words) >= large and abs(area["zero"] - other["zero"]) >= 0.25 else []
    guesses = [(f" {name}", 0.02, area.get(name, {}), other.get(name, {})) for name in ("as_half", "as_word")]
    for name, apart, one, two in [("", 0.001, area, other)] if "not_finite" in area else guesses:
        if abs(one.get("not_finite", 0) - two.get("not_finite", 0)) >= apart:
            found.append("not finite" + name)
        sizes = [one.get("median"), two.get("median")]
        told_apart = not name or name == " as_word" and max(words) <= FEW_WORDS
        if told_apart and None not in sizes and min(sizes) >= smallest and max(sizes) >= 8 * min(sizes):
            found.append("size")
    return found


def told(area):
    if area is None:
        return "nothing"
    parts = [f"{area['words']} words", f"{area['zero']:.0%} zero"]
    for name in ("", "as_half", "as_word"):
        reading = area if not name else area.get(name, {})
        if "not_finite" in reading and (not name or reading["not_finite"]):
            parts.append(f"{reading['not_finite']:.2%} not finite{name.replace('_', ' ') and ' ' + name.replace('_', ' ')}")
        if "median" in reading and (not name or name == "as_word" and area["words"] <= FEW_WORDS):
            parts.append(f"typically {reading['median']:g}")
    return ", ".join(parts)


def render(first, second, top):
    pairs = pairs_of(first, second)
    alone = [entry for entry, other in pairs if other is None]
    lines = []
    for entry, other in pairs:
        for area, twin in same_area(entry, other) if other else ():
            if reasons := contrast(area, twin):
                shown = area or twin
                used = " ".join(f"{stage} {name}" for stage, name in entry["programs"]) or "no shader"
                lines.append(f"  {entry['pass']} / {other['pass']} ({entry['kind']}, frame {entry['frame']}) {shown['area']} {shown['format']}, "
                             f"{' and '.join(reasons)}: {told(area)} / {told(twin)}; {used}")
    head = [f"{len(first)} and {len(second)} passes, {len(pairs) - len(alone)} with the same shaders in both, {len(alone)} only in the first",
            f"{len(lines)} areas of another kind, first record / second record, in the order of the first:"]
    return "\n".join(head + lines[:top])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record", help="replay a capture and sum up its passes")
    recording.add_argument("capture", type=Path, help="directory of the frame capture")
    recording.add_argument("--replay", type=Path, required=True, help="agc_frame_replay")
    recording.add_argument("--out", type=Path, required=True, help="the record to write, which must not exist yet")
    comparing = commands.add_parser("compare", help="name the passes that differ between two records")
    comparing.add_argument("first", type=Path)
    comparing.add_argument("second", type=Path)
    comparing.add_argument("--top", type=int, default=40, help="length of the list (default 40)")
    options = parser.parse_args(argv)
    try:
        if options.command == "record":
            if options.out.exists():
                raise ValueError(f"{options.out} exists already")
            print(f"{record(options.replay.resolve(), options.capture.resolve(), options.out)} passes in {options.out}")
        else:
            print(render(read_record(options.first), read_record(options.second), options.top))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"frame_replay_values: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
