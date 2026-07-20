from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_manifest(path: Path) -> list[dict]:
    return load_jsonl(path)


def thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def build_sheet(cells: list[dict], out_path: Path, title: str, columns: int, thumb_size: tuple[int, int]) -> None:
    label_h = 50
    title_h = 40
    rows = math.ceil(len(cells) / columns)
    sheet = Image.new("RGB", (columns * thumb_size[0], title_h + rows * (thumb_size[1] + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(0, 0, 0))
    for index, cell in enumerate(cells):
        col = index % columns
        row = index // columns
        x = col * thumb_size[0]
        y = title_h + row * (thumb_size[1] + label_h)
        sheet.paste(thumb(Path(cell["path"]), thumb_size), (x, y))
        draw.text((x + 4, y + thumb_size[1] + 4), cell["label"][:36], fill=(0, 0, 0))
        draw.text((x + 4, y + thumb_size[1] + 24), cell.get("sub", "")[:36], fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def build_sheet_chunks(
    cells: list[dict],
    out_dir: Path,
    stem: str,
    title: str,
    columns: int,
    thumb_size: tuple[int, int],
    chunk_size: int,
) -> None:
    for offset in range(0, len(cells), chunk_size):
        chunk = cells[offset : offset + chunk_size]
        page = offset // chunk_size + 1
        out_path = out_dir / f"{stem}_{page:02d}.jpg"
        build_sheet(chunk, out_path, f"{title} page {page}", columns=columns, thumb_size=thumb_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make case sheets for the corn YOLO box -> YOLO-seg pipeline.")
    parser.add_argument("--box-metadata", type=Path, default=Path("data/corn_yolo_box_reid_rotated_v1/metadata.jsonl"))
    parser.add_argument("--seg-manifest", type=Path, default=Path("data/corn_yolo_box_crop_visible_seg_v4_yolocrop_conf015_primary/manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/analysis/corn_pipeline_yolo_box_plus_seg_v4"))
    args = parser.parse_args()

    metadata = load_jsonl(args.box_metadata)
    seg_rows = load_manifest(args.seg_manifest)

    pair_seen: set[tuple[str, str]] = set()
    pair_cells: list[dict] = []
    for row in metadata:
        key = (str(row.get("pair_folder", "")), Path(str(row.get("overlay_path", ""))).name)
        if key in pair_seen:
            continue
        pair_seen.add(key)
        pair_cells.append(
            {
                "path": row["overlay_path"],
                "label": str(row.get("pair_folder", "")),
                "sub": Path(str(row.get("original_source_path") or row.get("source_path", ""))).name,
            }
        )

    id_seen: set[str] = set()
    id_cells: list[dict] = []
    all_seg_cells: list[dict] = []
    for row in sorted(seg_rows, key=lambda item: (item.get("pid", ""), item.get("source", ""))):
        pid = str(row.get("pid", ""))
        all_seg_cells.append(
            {
                "path": row["overlay"],
                "label": pid,
                "sub": Path(str(row.get("source", ""))).name,
            }
        )
        if pid in id_seen:
            continue
        id_seen.add(pid)
        id_cells.append(
            {
                "path": row["overlay"],
                "label": pid,
                "sub": Path(str(row.get("source", ""))).name,
            }
        )

    build_sheet(pair_cells[:60], args.out_dir / "corn_yolo_box_pair_overlay_cases.jpg", "YOLO box on paired/combined corn images", columns=3, thumb_size=(320, 260))
    build_sheet(id_cells[:120], args.out_dir / "corn_yolo_box_crop_seg_one_case_per_id.jpg", "YOLO box crop + YOLO-seg: one case per corn ID", columns=5, thumb_size=(220, 320))
    build_sheet_chunks(
        all_seg_cells,
        args.out_dir,
        "corn_yolo_box_crop_seg_all_cases",
        "YOLO box crop + YOLO-seg: all crop cases",
        columns=5,
        thumb_size=(220, 320),
        chunk_size=60,
    )
    print(f"pair_cases={len(pair_cells)} id_cases={len(id_cells)} all_seg_cases={len(all_seg_cells)} out={args.out_dir}")


if __name__ == "__main__":
    main()
