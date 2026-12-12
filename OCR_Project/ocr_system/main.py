import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR.parent / "picture" / "2026_12_03" / "2026_12_03"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# ROI coordinates are for the 1600 x 1200 sample image: left, top, right, bottom.
DATE_REGION = (360, 340, 1000, 650)
OUTPUT_DIR = BASE_DIR / "output"
CSV_PATH = OUTPUT_DIR / "date_ocr_results.csv"
CSV_HEADER = ["序号", "文件名", "时间戳", "生产日期", "保质期"]


def extract_dates(results):
    lines = []
    for result in results:
        texts = result["rec_texts"]
        boxes = result["rec_polys"]
        if len(texts) != len(boxes):
            raise ValueError("OCR 文本和位置数量不一致")
        for text, box in zip(texts, boxes):
            text = text.strip()
            if not re.fullmatch(r"[0-9]{8}", text):
                raise ValueError(f"日期区域包含无法识别为 8 位数字的文本: {text!r}")
            y = sum(point[1] for point in box) / len(box)
            lines.append((y, text))

    if len(lines) != 2:
        raise ValueError(f"日期区域应识别出两行 8 位数字，实际识别出 {len(lines)} 行")
    lines.sort(key=lambda line: line[0])
    return lines[0][1], lines[1][1]


def save_to_csv(csv_path, image_path, production_date, expiry_date):
    next_id = 1
    has_header = csv_path.exists() and csv_path.stat().st_size > 0
    if has_header:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            if next(reader, None) != CSV_HEADER:
                raise ValueError(f"CSV 表头不匹配: {csv_path}")
            for row in reader:
                if len(row) != len(CSV_HEADER) or not row[0].isdigit():
                    raise ValueError(f"CSV 数据格式错误: {row}")
                next_id = max(next_id, int(row[0]) + 1)

    with csv_path.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        if not has_header:
            writer.writerow(CSV_HEADER)
        writer.writerow([
            next_id,
            image_path.name,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            production_date,
            expiry_date,
        ])


def recognize_image(ocr, image_path):
    with Image.open(image_path) as image:
        left, top, right, bottom = DATE_REGION
        if image.width < right or image.height < bottom:
            raise ValueError(f"图片尺寸 {image.size} 小于日期区域 {DATE_REGION}")
        crop = image.convert("RGB").crop(DATE_REGION)
        image_bgr = np.asarray(crop)[:, :, ::-1].copy()

    results = list(ocr.predict(image_bgr))
    production_date, expiry_date = extract_dates(results)
    return results, production_date, expiry_date


def main():
    from paddleocr import PaddleOCR

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"图片文件夹不存在: {IMAGE_DIR}")
    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"图片文件夹中没有支持的图片: {IMAGE_DIR}")

    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="paddle",
    )
    OUTPUT_DIR.mkdir(exist_ok=True)
    image_output_dir = OUTPUT_DIR / "img"
    image_output_dir.mkdir(exist_ok=True)
    failed = 0
    for image_path in images:
        try:
            results, production_date, expiry_date = recognize_image(ocr, image_path)
        except (OSError, ValueError) as error:
            failed += 1
            print(f"识别失败 {image_path.name}: {error}", file=sys.stderr)
            continue
        for result in results:
            result.save_to_img(str(image_output_dir / f"{image_path.name}_ocr_res.png"))
        save_to_csv(CSV_PATH, image_path, production_date, expiry_date)
        print(f"{image_path.name}: 生产日期 {production_date}, 到期日期 {expiry_date}")

    print(f"完成: 成功 {len(images) - failed} 张，失败 {failed} 张")
    print(f"CSV 文件: {CSV_PATH}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
