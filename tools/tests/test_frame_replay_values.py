import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_replay_values as values

TARGET = 0x12_3456_0000
KEYS = TARGET + 0x80_0000
FLOAT_TARGET = 7 << 8 | 12 << 2


def stream(*passes, end=True):
    data = b""
    for name, runs in passes:
        words = b"".join(part for _, part in runs)
        data += struct.pack("<4Q", values.RECORD_MARK, len(name), len(runs), len(words)) + name.encode()
        data += b"".join(struct.pack("<2Q", address, len(part)) for address, part in runs) + words
    return io.BytesIO(data + (struct.pack("<4Q", values.END_MARK, 0, 0, 0) if end else b""))


def target_registers(base=TARGET, keys=KEYS, info=FLOAT_TARGET):
    return [[0x318, base >> 8 & 0xFFFFFFFF], [0x31C, info], [0x325, keys >> 8 & 0xFFFFFFFF], [0x390, base >> 40], [0x3A8, keys >> 40]]


def sums(runs, targets=()):
    ((_, addresses, sizes, data),) = values.passes_of(stream(("0.0.1", runs)))
    return values.summarize(values.sampled(addresses, sizes, data), targets)


def halves(*numbers):
    return struct.pack(f"<{len(numbers)}e", *numbers)


def entry(name, areas, programs=(("compute", "aa"),), kind="dispatch"):
    return {"pass": name, "kind": kind, "frame": 0, "programs": [list(program) for program in programs], "words": 0, "areas": areas}


def color(words=4096, zero=0.0, not_finite=0.0, **more):
    return {"area": "color 0", "format": "16_16_16_16_float", "address": TARGET, "words": words, "zero": zero, "not_finite": not_finite} | more


class FrameReplayValuesTests(unittest.TestCase):
    def test_reads_every_pass_up_to_the_end_mark(self):
        read = list(values.passes_of(stream(("0.0.1", [(64, b"abcd"), (128, b"efghijkl")]), ("1.0.2", []))))
        self.assertEqual([(name, list(addresses), list(sizes), bytes(data)) for name, addresses, sizes, data in read],
                         [("0.0.1", [64, 128], [4, 8], b"abcdefghijkl"), ("1.0.2", [], [], b"")])

    def test_a_replay_that_stopped_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "without its end mark"):
            list(values.passes_of(stream(("0.0.1", []), end=False)))
        with self.assertRaisesRegex(ValueError, "inside a pass"):
            list(values.passes_of(io.BytesIO(stream(("0.0.1", [(64, b"abcdefgh")]), end=False).getvalue()[:-4])))

    def test_a_target_and_its_keys_are_told_apart(self):
        found = sums([(TARGET, halves(0.5, 0.25, 0.5, 1.0) * 512), (KEYS, b"\xff" * 256)], target_registers())
        self.assertEqual(found["words"], 1024 + 64)
        self.assertEqual([(area["area"], area["format"], area["address"], area["words"]) for area in found["areas"]],
                         [("color 0", "16_16_16_16_float", TARGET, 1024), ("color 0 keys", "keys", KEYS, 64)])
        self.assertEqual(found["areas"][0]["median"], 0.5)

    def test_neighbouring_targets_are_split(self):
        found = sums([(TARGET, halves(0.5, 0.5) * 1024 + b"\xff\xff\xff\xff" * 1024)], target_registers(keys=TARGET + 4096))
        self.assertEqual([(area["area"], area["words"], area["zero"]) for area in found["areas"]], [("color 0", 1024, 0.0), ("color 0 keys", 1024, 0.0)])

    def test_depth_its_stencil_and_keys_are_told_apart(self):
        planes = [[register, value] for at, pair in ((TARGET, (0x014, 0x01C)), (TARGET + 0x10000, (0x015, 0x01D)), (TARGET + 0x20000, (0x005, 0x01E)))
                  for register, value in zip(pair, (at >> 8 & 0xFFFFFFFF, at >> 40))]
        found = sums([(TARGET, struct.pack("<16f", *[0.25] * 16)), (TARGET + 0x10000, b"\1" * 32), (TARGET + 0x20000, b"\xff" * 16)], planes)
        self.assertEqual([(area["area"], area["words"], area.get("median")) for area in found["areas"]], [("depth", 16, 0.25), ("stencil", 8, None), ("depth keys", 4, None)])

    def test_memory_far_apart_is_two_areas(self):
        found = sums([(0x1000, b"\0" * 64), (0x1100, b"\0" * 64), (0x1000 + 4 * values.AREA_GAP, struct.pack("<8f", *[2.0] * 8))])
        self.assertEqual([(area["address"], area["words"], area["zero"]) for area in found["areas"]], [(0x1000, 32, 1.0), (0x1000 + 4 * values.AREA_GAP, 8, 0.0)])
        self.assertEqual(found["areas"][1]["as_word"], {"not_finite": 0.0, "median": 2.0})

    def test_many_runs_and_words_are_sampled_over_the_whole_area(self):
        runs = [(TARGET + 8 * index, struct.pack("<f", 0.0 if index < 30000 else 4.0)) for index in range(60000)]
        (area,) = sums(runs)["areas"]
        self.assertEqual(area["words"], 60000)
        self.assertAlmostEqual(area["zero"], 0.5, delta=0.01)

    def test_values_that_are_not_finite_are_counted_by_format(self):
        nan = float("nan")
        found = sums([(TARGET, halves(nan, 1.0, 0.0, 0.0) * 256)], target_registers())
        self.assertEqual((found["areas"][0]["not_finite"], found["areas"][0]["zero"], found["areas"][0]["median"]), (0.25, 0.5, 1.0))
        packed = struct.pack("<I", 0x3C0 | 31 << 17 | 14 << 27)
        found = sums([(TARGET, packed * 64)], target_registers(info=7 << 8 | 7 << 2))
        self.assertEqual((found["areas"][0]["format"], found["areas"][0]["not_finite"], found["areas"][0]["median"]), ("11_11_10_float", 0.3333, 0.5))

    def test_small_packed_floats_have_their_value(self):
        self.assertEqual(values.packed([1 | 1 << 17]), [2.0 ** -20, 2.0 ** -14, 0.0])

    def test_join_keeps_the_shaders_and_refuses_a_missing_pass(self):
        lines = [{"kind": "start"}, {"pass": "cpu.0", "kind": "cpu"}, {"pass": "0.0.1", "kind": "draw", "frame": 1, "work": 2, "targets": target_registers(),
                 "programs": [{"stage": "pixel", "address": 4096, "hash": "bb"}, {"stage": "pixel", "address": 8192, "hash": "bb"}]}, {"kind": "end"}]
        ((_, addresses, sizes, data),) = values.passes_of(stream(("0.0.1", [(TARGET, halves(1.0, 1.0) * 8)])))
        (joined,) = values.joined(lines, {"0.0.1": values.sampled(addresses, sizes, data)})
        self.assertEqual((joined["pass"], joined["work"], joined["programs"], joined["areas"][0]["area"]), ("0.0.1", 2, [("pixel", "bb")], "color 0"))
        with self.assertRaisesRegex(ValueError, "no bytes of pass 0.0.1"):
            list(values.joined(lines, {}))

    def test_a_black_pass_is_named_beside_the_normal_one(self):
        other = (("compute", "bb"),)
        black = [entry("0.0.1", [color()]), entry("0.0.2", [color(zero=1.0)], other), entry("0.0.9", [color()], (("compute", "only"),))]
        normal = [entry("0.4.0", [color()], (("compute", "new"),)), entry("0.4.1", [color()]), entry("0.4.2", [color(zero=0.1, median=0.3)], other)]
        text = values.render(black, normal, 40).splitlines()
        self.assertEqual(text[0], "3 and 3 passes, 2 with the same shaders in both, 1 only in the first")
        self.assertEqual(len(text), 3, text)
        self.assertIn("0.0.2 / 0.4.2 (dispatch, frame 0) color 0 16_16_16_16_float, zero: 4096 words, 100% zero, 0.00% not finite / 4096 words, 10% zero, 0.00% not finite, typically 0.3; compute bb", text[2])

    def test_what_counts_as_another_kind(self):
        for other, reasons in ((color(), []), (color(words=100), ["words"]), (None, ["words"]), (color(zero=0.2), []), (color(not_finite=0.01), ["not finite"])):
            self.assertEqual(values.contrast(color(), other), reasons)
        self.assertEqual(values.contrast(color(median=0.1), color(median=0.9)), ["size"])
        self.assertEqual(values.contrast(color(words=64, zero=1.0), color(words=64)), [])
        one = {"area": "memory", "format": "unknown", "address": 0, "words": 1, "zero": 0.0}
        self.assertEqual(values.contrast(one | {"as_word": {"not_finite": 0.0, "median": 1e-5}}, one | {"as_word": {"not_finite": 0.0, "median": 0.5}}), ["size"])
        self.assertEqual(values.contrast(one | {"as_word": {"not_finite": 1.0}}, one | {"as_word": {"not_finite": 0.0, "median": 0.5}}), ["not finite as_word"])
        self.assertEqual(values.contrast(one | {"as_word": {"not_finite": 0.0, "median": 1e-44}}, one | {"as_word": {"not_finite": 0.0, "median": 1e-42}}), [])
        plain = {"area": "memory", "format": "unknown", "address": 0, "words": 4096, "zero": 0.0}
        self.assertEqual(values.contrast(plain | {"as_half": {"not_finite": 0.01}}, plain | {"as_half": {"not_finite": 0.0}}), [])
        self.assertEqual(values.contrast(plain | {"as_word": {"not_finite": 0.5}, "as_half": {"not_finite": 0.0}}, plain | {"as_word": {"not_finite": 0.0}, "as_half": {"not_finite": 0.0}}), ["not finite as_word"])

    def test_areas_without_a_partner_are_compared_with_nothing(self):
        memory = {"area": "memory", "format": "unknown", "address": 0, "words": 4096, "zero": 0.0}
        pairs = list(values.same_area({"areas": [color(), memory]}, {"areas": [memory, memory, color() | {"area": "depth"}]}))
        self.assertEqual([(one and one["area"], two and two["area"]) for one, two in pairs], [("color 0", None), ("memory", "memory"), (None, "memory"), (None, "depth")])

    def test_areas_of_one_name_are_paired_one_by_one(self):
        pairs = list(values.same_area({"areas": [color(words=9), color(words=5), color(words=2)]}, {"areas": [color(words=8), color(words=4)]}))
        self.assertEqual([(one["words"], two and two["words"]) for one, two in pairs], [(9, 8), (5, 4), (2, None)])

    def test_compare_reads_only_records(self):
        with tempfile.TemporaryDirectory() as folder:
            record, wrong = Path(folder, "record"), Path(folder, "wrong")
            record.write_text(json.dumps({"kind": "values", "version": 1, "device": "x"}) + "\n" + json.dumps(entry("0.0.1", [color()])) + "\n", encoding="utf-8")
            wrong.write_text(json.dumps({"kind": "start"}) + "\n", encoding="utf-8")
            self.assertEqual(len(values.read_record(record)), 1)
            said = io.StringIO()
            with redirect_stderr(said):
                self.assertEqual(values.main(["compare", str(record), str(wrong)]), 2)
            self.assertIn("is no record of this script", said.getvalue())


if __name__ == "__main__":
    unittest.main()
