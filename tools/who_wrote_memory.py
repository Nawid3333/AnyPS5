"""Lists what the graphics driver did with one piece of memory, from the log that APS5_CAPTURE_TRACE writes.

Record the log of one run:

    APS5_CAPTURE_TRACE=1 APS5_CAPTURE_TRACE_PATH=trace.log \\
    APS5_CAPTURE_TRACE_PREFIXES='image-write ,buffer-write ,upload image=,refresh image=,writeback image=' ./app.elf

Then name the memory, or the size of the image that lies there (its address changes from run to run):

    python3 who_wrote_memory.py trace.log --image-bytes 0x164000 --part 0x0:0x1000
    python3 who_wrote_memory.py trace.log --memory 0x326619000:0x1000

For each such image it prints the last events that touched the part before the image was first used, and the first ones after.
The log and the output hold addresses, sizes and counters, and nothing of the title.
"""

import argparse
import collections
from pathlib import Path
import re
import sys

EVENT = re.compile(r"(\d+) (\d+)us (image-write|buffer-write|upload|refresh|writeback) (.*)")
FIELD = re.compile(r"(\w+)=(\S+)")


def number(text):
    return int(text, 0)


def span(text):
    first, _, size = text.partition(":")
    if not size:
        raise argparse.ArgumentTypeError("write it as <first>:<size>, for example 0x0:0x1000")
    return number(first), number(size)


def events(path):
    """(line, seconds, kind, first address, bytes or None, text) of each event; an image's size is known since its last upload."""
    sizes = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if "capture-trace-dropped" in line:
                yield 0, 0.0, "dropped", 0, None, line.strip()
                continue
            match = EVENT.match(line)
            if match is None:
                continue
            fields = dict(FIELD.findall(match[4]))
            try:
                if match[3] == "buffer-write":
                    address, size = int(fields["address"], 16), int(fields["bytes"])
                else:
                    address = int(fields["image"], 16)
                    if "bytes" in fields:
                        sizes[address] = int(fields["bytes"])
                    size = sizes.get(address)
            except (KeyError, ValueError):
                continue
            yield int(match[1]), int(match[2]) / 1e6, match[3], address, size, match[4]


def places_of(path, image_bytes, part):
    found = collections.OrderedDict()
    for _, _, kind, address, size, _ in events(path):
        if kind == "upload" and size == image_bytes:
            found.setdefault(address)
    return [(address, address + part[0], part[1]) for address in found]


def report(path, image, first, size, before, after):
    earlier = collections.deque(maxlen=before)
    later = []
    dropped = total = 0
    used = image is None
    for line, seconds, kind, address, length, text in events(path):
        if kind == "dropped":
            dropped += 1
            continue
        if not (address < first + size and address + (length or 1) > first):
            continue
        total += 1
        if not used and address == image and kind == "upload":
            used = True
            later.append(f"  {line:>10} {seconds:10.3f} s  {kind} {text}   <- first use of the image")
        elif used:
            if len(later) < after:
                later.append(f"  {line:>10} {seconds:10.3f} s  {kind} {text}")
        else:
            earlier.append(f"  {line:>10} {seconds:10.3f} s  {kind} {text}")
    name = f"image 0x{image:x}, " if image is not None else ""
    print(f"{name}memory 0x{first:x} to 0x{first + size:x}: {total} events touched it" + (f"; the log lost records at {dropped} places" if dropped else ""))
    print("\n".join([*earlier, *later]) or "  none")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    place = parser.add_mutually_exclusive_group(required=True)
    place.add_argument("--image-bytes", type=number, help="size of the image in guest memory, all levels")
    place.add_argument("--memory", type=span, help="<address>:<size>")
    parser.add_argument("--part", type=span, default=(0, 0x1000), help="the part of the image to look at, default 0x0:0x1000")
    parser.add_argument("--before", type=int, default=30)
    parser.add_argument("--after", type=int, default=30)
    args = parser.parse_args(argv)
    places = [(None, *args.memory)] if args.memory else places_of(args.log, args.image_bytes, args.part)
    if not places:
        sizes = collections.Counter(size for _, _, kind, _, size, _ in events(args.log) if kind == "upload")
        near = sorted(sizes, key=lambda size: abs(size - args.image_bytes))[:10]
        print(f"no image of {args.image_bytes:#x} bytes was uploaded; the sizes next to it: " + ", ".join(f"{size:#x} ({sizes[size]} times)" for size in near))
        return 1
    for image, first, size in places:
        report(args.log, image, first, size, args.before, args.after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
