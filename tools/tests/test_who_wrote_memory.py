import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import who_wrote_memory

LOG = """1 10us capture-trace-filter active=1
2 20us upload image=300000000 bytes=2097152 generation=1 reason=first partial=0
3 30us image-write image=300000000 first=0 count=1 generation=2
4 40us buffer-write batch=9 address=300102000 bytes=4096 label=0
5 50us buffer-write batch=9 address=300100ffc bytes=8 label=0
6 60us upload image=300100000 bytes=1458176 generation=3 reason=first partial=0
7 70us image-write image=300100000 first=0 count=1 generation=3
8 80us capture-trace-dropped records=7
"""


class WhoWroteMemoryTests(unittest.TestCase):
    def run_on_log(self, *arguments):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder, "trace.log")
            log.write_text(LOG, encoding="utf-8")
            said = io.StringIO()
            with redirect_stdout(said):
                code = who_wrote_memory.main([str(log), *arguments])
        return code, said.getvalue()

    def test_the_image_is_found_by_its_size_and_only_what_touches_the_part_is_listed(self):
        code, text = self.run_on_log("--image-bytes", "0x164000")
        self.assertEqual(code, 0)
        self.assertEqual([line.split()[0] for line in text.splitlines()[1:]], ["2", "3", "5", "6", "7"])
        self.assertIn("image 0x300100000, memory 0x300100000 to 0x300101000: 5 events touched it; the log lost records at 1 places", text)
        self.assertIn("first use of the image", text.splitlines()[4])

    def test_a_named_piece_of_memory(self):
        self.assertEqual([line.split()[0] for line in self.run_on_log("--memory", "0x300102000:0x1000")[1].splitlines()[1:]], ["2", "3", "4", "6", "7"])

    def test_a_size_no_image_has_names_the_next_ones(self):
        code, text = self.run_on_log("--image-bytes", "0x165000")
        self.assertEqual(code, 1)
        self.assertIn("0x164000 (1 times), 0x200000 (1 times)", text)


if __name__ == "__main__":
    unittest.main()
