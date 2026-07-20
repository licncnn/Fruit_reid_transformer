from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Wogan model attention against SAM foreground regions.")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--rottrans-config", type=Path, required=True)
    parser.add_argument("--adafreq-config", type=Path, required=True)
    parser.add_argument("--hfa-rw-weight", type=Path, required=True)
    parser.add_argument("--ra-v1-weight", type=Path, required=True)
    parser.add_argument("--adafreq-weight", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--edge-radius", type=int, default=5)
    parser.add_argument("--thumb-size", type=int, default=192)
    parser.add_argument("--case-summary", type=Path, default=None)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def localize_path(path: str | Path, repo_root: Path) -> Path:
    text = str(path).replace("\\", "/")
    marker = "/Fruit_reid_transformer/"
    if marker in text and not Path(text).exists():
        rel = text.split(marker, 1)[1]
        return repo_root / rel
    return Path(path)


def load_eval_records(manifest: Path, split: str, repo_root: Path) -> tuple[dict, list[dict], list[dict]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    eval_payload = payload["eval"]
    if isinstance(eval_payload, dict) and split in eval_payload:
        eval_payload = eval_payload[split]
    query = eval_payload["query"]
    gallery = eval_payload.get("gallery", [])
    for section in (payload.get("train", []), query, gallery):
        for item in section:
            item["path"] = str(localize_path(item["path"], repo_root))
    return payload, query, gallery


def mask_path_for(image_path: str, image_root: Path, mask_root: Path) -> Path:
    path = Path(image_path)
    try:
        rel = path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{path.stem}.png"
    except ValueError:
        return mask_root / path.parent.name / f"{path.stem}.png"


def read_mask(image: Image.Image, image_path: str, image_root: Path, mask_root: Path) -> Image.Image:
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if mask_path.exists():
        mask = Image.open(mask_path).convert("L").resize(image.size, Image.Resampling.NEAREST)
    else:
        mask = Image.new("L", image.size, 255)
    arr = (np.asarray(mask) > 127).astype(np.uint8)
    return Image.fromarray((arr * 255).astype(np.uint8), mode="L")


def region_masks(mask: Image.Image, edge_radius: int) -> dict[str, np.ndarray]:
    arr = (np.asarray(mask) > 127).astype(np.uint8)
    kernel = np.ones((edge_radius * 2 + 1, edge_radius * 2 + 1), dtype=np.uint8)
    dilated = cv2.dilate(arr, kernel, iterations=1)
    eroded = cv2.erode(arr, kernel, iterations=1)
    edge = (dilated > eroded)
    inside = arr > 0
    inner = eroded > 0
    outside = arr == 0
    return {
        "inside": inside,
        "inner": inner,
        "edge": edge,
        "outside": outside,
    }


def activate_framework(repo_root: Path, framework: str) -> None:
    root_name = "RotTrans" if framework == "rottrans" else "AdaFreq"
    root = (repo_root / "third_party" / root_name).resolve()
    third_party_roots = {
        str((repo_root / "third_party" / "RotTrans").resolve()),
        str((repo_root / "third_party" / "AdaFreq").resolve()),
    }
    sys.path[:] = [entry for entry in sys.path if entry not in third_party_roots]
    for module_name in list(sys.modules):
        if module_name.split(".", 1)[0] in {"config", "datasets", "model", "utils", "processor", "solver", "loss", "layers"}:
            del sys.modules[module_name]
    sys.path.insert(0, str(root))


def cfg_for_model(repo_root: Path, framework: str, config_file: Path, pretrain: Path, weight: Path, device_id: str):
    activate_framework(repo_root, framework)
    from config import cfg as base_cfg

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(config_file))
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(device_id)
    cfg.MODEL.PRETRAIN_PATH = str(pretrain)
    if framework == "adafreq":
        # Wogan manifests use a single synthetic camera; the AdaFreq Apple config
        # enables SIE_CAMERA by default, which does not match the Wogan checkpoints.
        cfg.MODEL.SIE_CAMERA = False
        cfg.MODEL.SIE_VIEW = False
    cfg.TEST.WEIGHT = str(weight)
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()
    return cfg


def build_model(repo_root: Path, framework: str, config_file: Path, pretrain: Path, weight: Path, device_id: str, num_classes: int):
    cfg = cfg_for_model(repo_root, framework, config_file, pretrain, weight, device_id)
    from model import make_model

    model = make_model(cfg, num_class=num_classes, camera_num=1, view_num=1)
    model.load_param(str(weight))
    return cfg, model


def extract_rottrans_attention(model) -> np.ndarray | None:
    blocks = getattr(getattr(model, "base", None), "blocks", None)
    if blocks is None:
        return None
    for block in reversed(list(blocks)):
        attn = getattr(getattr(block, "attn", None), "last_attn", None)
        if attn is not None:
            arr = attn.detach().float().cpu().numpy()
            cls = arr[:, :, 0, 1:]
            return cls.mean(axis=1)
    return None


def extract_adafreq_attention() -> np.ndarray | None:
    try:
        from model.backbones.get_atten import get_local
    except Exception:
        return None
    cache = getattr(get_local, "cache", {})
    attns = cache.get("Attention.forward")
    if not attns:
        return None
    arr = np.asarray(attns[-1])
    cls = arr[:, :, 0, 1:]
    get_local.clear()
    return cls.mean(axis=1)


def prepare_adafreq_attention_cache() -> None:
    from model.backbones.get_atten import get_local

    for key in list(get_local.cache.keys()):
        get_local.cache[key] = []

    # AdaFreq's eval forward clears get_local.cache immediately after the base
    # forward. Disable that clear only inside this visualization process so the
    # attention maps remain available after model(images).
    get_local.clear = classmethod(lambda cls: None)


def infer_grid(num_tokens: int, model, cfg) -> tuple[int, int]:
    base = getattr(model, "base", None)
    num_y = int(getattr(base, "num_y", 0) or 0)
    num_x = int(getattr(base, "num_x", 0) or 0)
    if num_x > 0 and num_y > 0 and num_x * num_y == num_tokens:
        return num_y, num_x
    side = int(round(num_tokens ** 0.5))
    if side * side == num_tokens:
        return side, side
    h, w = list(cfg.INPUT.SIZE_TEST)
    ratio = h / max(w, 1)
    num_y = int(round((num_tokens * ratio) ** 0.5))
    num_y = max(num_y, 1)
    num_x = max(num_tokens // num_y, 1)
    if num_x * num_y != num_tokens:
        num_y = side
        num_x = max(num_tokens // max(side, 1), 1)
    return num_y, num_x


def attention_to_image(attention: np.ndarray, model, cfg, image_size: tuple[int, int]) -> np.ndarray:
    vector = np.asarray(attention, dtype=np.float32).reshape(-1)
    grid_y, grid_x = infer_grid(vector.size, model, cfg)
    usable = grid_y * grid_x
    if usable != vector.size:
        vector = vector[:usable]
    grid = vector.reshape(grid_y, grid_x)
    grid = grid - float(grid.min())
    denom = float(grid.max())
    if denom > 1e-8:
        grid = grid / denom
    width, height = image_size
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC).clip(0.0, 1.0)


def attention_region_stats(attn: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    total = float(attn.sum()) + 1e-12
    return {
        "inside_ratio": float(attn[masks["inside"]].sum() / total),
        "inner_ratio": float(attn[masks["inner"]].sum() / total),
        "edge_ratio": float(attn[masks["edge"]].sum() / total),
        "outside_ratio": float(attn[masks["outside"]].sum() / total),
    }


def overlay_heatmap(image: Image.Image, attn: np.ndarray, alpha: float = 0.45) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    heat = (attn.clip(0.0, 1.0) * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + heat_color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def mask_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    m = (np.asarray(mask) > 127)
    overlay = rgb.copy()
    overlay[m] = (overlay[m].astype(np.float32) * 0.55 + np.asarray([0, 210, 120], dtype=np.float32) * 0.45).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return Image.fromarray(overlay, mode="RGB")


def fit_cell(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def label_cell(image: Image.Image, text: str, width: int, label_h: int = 28) -> Image.Image:
    canvas = Image.new("RGB", (width, image.height + label_h), (255, 255, 255))
    canvas.paste(image, (0, label_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 6), text, fill=(0, 0, 0))
    return canvas


def select_cases(query: list[dict], max_cases: int, case_summary: Path | None) -> list[dict]:
    if case_summary and case_summary.exists():
        by_path = {str(item["path"]): item for item in query}
        rows: list[dict] = []
        with case_summary.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                path = row.get("query_path") or row.get("path")
                if path in by_path:
                    item = dict(by_path[path])
                    item["_case_type"] = row.get("case_type") or row.get("type") or "selected"
                    rows.append(item)
                if len(rows) >= max_cases:
                    return rows
    chosen = []
    seen_pid: set[str] = set()
    for item in query:
        pid = str(item["pid"])
        if pid in seen_pid:
            continue
        seen_pid.add(pid)
        item = dict(item)
        item["_case_type"] = "query_diverse_pid"
        chosen.append(item)
        if len(chosen) >= max_cases:
            break
    return chosen


def run_model_attention(
    *,
    repo_root: Path,
    framework: str,
    config_file: Path,
    pretrain: Path,
    weight: Path,
    device_id: str,
    num_classes: int,
    records: list[dict],
) -> tuple[object, object, list[np.ndarray]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    cfg, model = build_model(repo_root, framework, config_file, pretrain, weight, device_id, num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    maps: list[np.ndarray] = []
    with torch.no_grad():
        for item in records:
            image = Image.open(item["path"]).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            camids = torch.zeros(1, dtype=torch.long, device=device)
            viewids = torch.zeros(1, dtype=torch.long, device=device)
            if framework == "adafreq":
                prepare_adafreq_attention_cache()
            _ = model(tensor, cam_label=camids, view_label=viewids)
            if framework == "rottrans":
                attn = extract_rottrans_attention(model)
            else:
                attn = extract_adafreq_attention()
            if attn is None:
                raise RuntimeError(f"Could not extract attention for {framework} from {weight}")
            maps.append(attention_to_image(attn[0], model, cfg, image.size))
    return cfg, model, maps


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload, query, _gallery = load_eval_records(args.manifest, args.split, args.repo_root)
    cases = select_cases(query, args.max_cases, args.case_summary)
    num_classes = len({str(item["pid"]) for item in payload["train"]})

    model_specs = [
        ("HFA-RW", "rottrans", args.rottrans_config, args.hfa_rw_weight),
        ("RA-v1", "rottrans", args.rottrans_config, args.ra_v1_weight),
        ("AdaFreq", "adafreq", args.adafreq_config, args.adafreq_weight),
    ]

    all_maps: dict[str, list[np.ndarray]] = {}
    for label, framework, config_file, weight in model_specs:
        _cfg, _model, maps = run_model_attention(
            repo_root=args.repo_root,
            framework=framework,
            config_file=config_file,
            pretrain=args.pretrain,
            weight=weight,
            device_id=args.device_id,
            num_classes=num_classes,
            records=cases,
        )
        all_maps[label] = maps

    stat_rows: list[dict[str, object]] = []
    columns = ["Original", "SAM mask"] + [label for label, *_ in model_specs]
    cell = args.thumb_size
    label_h = 28
    sheet = Image.new("RGB", (len(columns) * cell, (len(cases) + 1) * (cell + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(columns):
        draw.text((col * cell + 5, 7), title, fill=(0, 0, 0))

    for row_idx, item in enumerate(cases):
        image = Image.open(item["path"]).convert("RGB")
        mask = read_mask(image, item["path"], args.image_root, args.mask_root)
        masks = region_masks(mask, args.edge_radius)
        views = [fit_cell(image, cell), fit_cell(mask_overlay(image, mask), cell)]
        for label, *_ in model_specs:
            attn = all_maps[label][row_idx]
            stats = attention_region_stats(attn, masks)
            stat_rows.append(
                {
                    "case_index": row_idx,
                    "case_type": item.get("_case_type", "query"),
                    "pid": item["pid"],
                    "path": item["path"],
                    "method": label,
                    **stats,
                }
            )
            views.append(fit_cell(overlay_heatmap(image, attn), cell))
        y = (row_idx + 1) * (cell + label_h)
        draw.text((5, y + 7), f"{row_idx:02d} {item.get('_case_type', 'query')} {item['pid']}", fill=(0, 0, 0))
        for col, view in enumerate(views):
            sheet.paste(view, (col * cell, y + label_h))

    sheet_path = args.out_dir / "wogan_attention_core_contact.jpg"
    sheet.save(sheet_path, quality=95)

    stats_path = args.out_dir / "wogan_attention_region_stats.tsv"
    with stats_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(stat_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(stat_rows)

    summary_rows: list[dict[str, object]] = []
    for label, *_ in model_specs:
        rows = [row for row in stat_rows if row["method"] == label]
        summary = {"method": label, "n": len(rows)}
        for key in ("inside_ratio", "inner_ratio", "edge_ratio", "outside_ratio"):
            vals = np.asarray([float(row[key]) for row in rows], dtype=np.float32)
            summary[f"{key}_mean"] = float(vals.mean())
            summary[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(summary)

    summary_path = args.out_dir / "wogan_attention_region_summary.tsv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    report = {
        "manifest": str(args.manifest),
        "split": args.split,
        "mask_root": str(args.mask_root),
        "num_cases": len(cases),
        "outputs": {
            "contact_sheet": str(sheet_path),
            "stats": str(stats_path),
            "summary": str(summary_path),
        },
        "methods": [{"label": label, "framework": framework, "weight": str(weight)} for label, framework, _config, weight in model_specs],
    }
    (args.out_dir / "visualization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
