import csv
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import main
from main import CSV_HEADER, save_to_csv


class SaveToCsvTests(unittest.TestCase):
    def test_creates_header_and_appends_records(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "results.csv"
            save_to_csv(csv_path, Path("first.png"), "20261203", "20271202")
            save_to_csv(csv_path, Path("second.png"), "20261204", "20271203")

            with csv_path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], CSV_HEADER)
            self.assertEqual(rows[1][:2], ["1", "first.png"])
            self.assertEqual(rows[1][3:], ["20261203", "20271202"])
            datetime.strptime(rows[1][2], "%Y-%m-%d %H:%M:%S")
            self.assertEqual(rows[2][:2], ["2", "second.png"])
            self.assertEqual(rows[2][3:], ["20261204", "20271203"])

    def test_rejects_unexpected_header(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "results.csv"
            csv_path.write_text("wrong,header\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV 表头不匹配"):
                save_to_csv(csv_path, Path("first.png"), "20261203", "20271202")
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "wrong,header\n")


class BatchRecognitionTests(unittest.TestCase):
    def test_processes_images_and_reports_bad_file(self):
        class FakeResult(dict):
            def save_to_img(self, path):
                Path(path).write_bytes(b"image")

        class FakeOCR:
            initializations = 0

            def __init__(self, **kwargs):
                FakeOCR.initializations += 1

            def predict(self, image):
                self_shape = (4, 4, 3)
                if image.shape != self_shape:
                    raise AssertionError(f"Unexpected image shape: {image.shape}")
                return [FakeResult({
                    "rec_texts": ["20261203", "20271202"],
                    "rec_polys": [
                        [[0, 0], [1, 0], [1, 1], [0, 1]],
                        [[0, 2], [1, 2], [1, 3], [0, 3]],
                    ],
                })]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            Image.new("RGB", (4, 4)).save(images / "a.png")
            Image.new("RGB", (4, 4)).save(images / "b.JPG")
            (images / "bad.png").write_bytes(b"not an image")
            (images / "ignore.txt").write_text("ignore", encoding="utf-8")
            output = root / "output"
            stderr = io.StringIO()
            with patch.object(main, "IMAGE_DIR", images), \
                    patch.object(main, "DATE_REGION", (0, 0, 4, 4)), \
                    patch.object(main, "OUTPUT_DIR", output), \
                    patch.object(main, "CSV_PATH", output / "results.csv"), \
                    patch.dict(sys.modules, {"paddleocr": types.SimpleNamespace(PaddleOCR=FakeOCR)}), \
                    redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as exit_error:
                    main.main()

            self.assertEqual(exit_error.exception.code, 1)
            self.assertIn("bad.png", stderr.getvalue())
            self.assertEqual(FakeOCR.initializations, 1)
            with (output / "results.csv").open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual([row[1] for row in rows[1:]], ["a.png", "b.JPG"])
            self.assertEqual({path.name for path in output.iterdir()}, {"results.csv", "img"})
            self.assertEqual(
                {path.name for path in (output / "img").iterdir()},
                {"a.png_ocr_res.png", "b.JPG_ocr_res.png"},
            )


if __name__ == "__main__":
    unittest.main()
