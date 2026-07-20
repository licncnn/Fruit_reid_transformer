from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize whether AdaFreq attention / HF maps cover dark pigment defects."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--case-tsv", type=Path, required=True)
    parser.add_argument("--case-group", default="clean_high")
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--adafreq-config", type=Path, required=True)
    parser.add_argument("--adafreq-weight", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--thumb-size", type=int, default=176)
    parser.add_argument("--filter-d", type=float, default=70.0)
    parser.add_argument("--pigment-blur-kernel", type=int, default=31)
    parser.add_argument("--pigment-dark-weight", type=float, default=0.70)
    parser.add_argument("--pigment-color-weight", type=float, default=0.30)
    return parser.parse_args()


def localize_path(path: str | Path, repo_root: Path) -> Path:
    text = str(path).replace("\\", "/")
    marker = "Fruit_reid_transformer/"
    if marker in text:
        return repo_root / text.split(marker, 1)[1]
    candidate = Path(text)
    if candidate.exists():
        return candidate
    return repo_root / text.lstrip("/")


def load_num_classes(manifest: Path, repo_root: Path) -> int:
    payload = json.loads(localize_path(manifest, repo_root).read_text(encoding="utf-8"))
    return len({str(item["pid"]) for item in payload.get("train", [])})


def load_cases(case_tsv: Path, repo_root: Path, group: str, max_cases: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with localize_path(case_tsv, repo_root).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if group and row.get("group") != group:
                continue
            path = localize_path(row["path"], repo_root)
            if not path.exists():
                continue
            rows.append(
                {
                    "group": row.get("group", group),
                    "pid": row.get("pid", path.parent.name),
                    "path": str(path),
                    "reliability": row.get("reliability", ""),
                    "connectivity": row.get("connectivity", ""),
                }
            )
            if len(rows) >= max_cases:
                break
    if not rows:
        raise RuntimeError(f"No cases found for group={group!r} in {case_tsv}")
    return rows


def activate_adafreq(repo_root: Path) -> None:
    roots = [
        str((repo_root / "third_party" / "RotTrans").resolve()),
        str((repo_root / "third_party" / "AdaFreq").resolve()),
    ]
    sys.path[:] = [entry for entry in sys.path if entry not in roots]
    for module_name in list(sys.modules):
        if module_name.split(".", 1)[0] in {
            "config",
            "datasets",
            "model",
            "utils",
            "processor",
            "solver",
            "loss",
            "layers",
        }:
            del sys.modules[module_name]
    sys.path.insert(0, str((repo_root / "third_party" / "AdaFreq").resolve()))


def build_adafreq_model(
    repo_root: Path,
    config_file: Path,
    pretrain: Path,
    weight: Path,
    device_id: str,
    num_classes: int,
):
    activate_adafreq(repo_root)
    from config import cfg as base_cfg
    from model import make_model

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(localize_path(config_file, repo_root)))
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(device_id)
    cfg.MODEL.PRETRAIN_PATH = str(localize_path(pretrain, repo_root))
    cfg.MODEL.SIE_CAMERA = False
    cfg.MODEL.SIE_VIEW = False
    cfg.TEST.WEIGHT = str(localize_path(weight, repo_root))
    cfg.TEST.IMS_PER_BATCH = 1
    cfg.freeze()

    model = make_model(cfg, num_class=num_classes, camera_num=1, view_num=1)
    model.load_param(str(localize_path(weight, repo_root)))
    return cfg, model


def prepare_adafreq_attention_cache() -> None:
    from model.backbones.get_atten import get_local

    for key in list(get_local.cache.keys()):
        get_local.cache[key] = []
    get_local.clear = classmethod(lambda cls: None)


def extract_adafreq_attention() -> np.ndarray | None:
    from model.backbones.get_atten import get_local

    cache = getattr(get_local, "cache", {})
    attns = cache.get("Attention.forward")
    if not attns:
        return None
    arr = np.asarray(attns[-1])
    cls_attention = arr[:, :, 0, 1:]
    return cls_attention.mean(axis=1)


def infer_grid(num_tokens: int, model, cfg) -> tuple[int, int]:
    base = getattr(model, "base", None)
    num_y = int(getattr(base, "num_y", 0) or 0)
    num_x = int(getattr(base, "num_x", 0) or 0)
    if num_y > 0 and num_x > 0 and num_y * num_x == num_tokens:
        return num_y, num_x
    side = int(round(num_tokens**0.5))
    if side * side == num_tokens:
        return side, side
    h, w = list(cfg.INPUT.SIZE_TEST)
    ratio = h / max(w, 1)
    num_y = max(1, int(round((num_tokens * ratio) ** 0.5)))
    num_x = max(1, num_tokens // num_y)
    return num_y, num_x


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    return (values - float(values.min())) / max(float(values.max() - values.min()), 1e-6)


def attention_to_image(attention: np.ndarray, model, cfg, image_size: tuple[int, int]) -> np.ndarray:
    vector = np.asarray(attention, dtype=np.float32).reshape(-1)
    grid_y, grid_x = infer_grid(vector.size, model, cfg)
    usable = grid_y * grid_x
    if usable != vector.size:
        vector = vector[:usable]
    grid = normalize_map(vector.reshape(grid_y, grid_x))
    width, height = image_size
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC).clip(0.0, 1.0)


def high_frequency_map(rgb: np.ndarray, filter_d: float) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    height, width = gray.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    dist2 = (yy - center_y) ** 2 + (xx - center_x) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * float(filter_d) ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    return normalize_map(high)


def odd_kernel(kernel: int, height: int, width: int) -> int:
    limit = max(3, min(height, width) - 1)
    if limit % 2 == 0:
        limit -= 1
    kernel = max(3, min(int(kernel), limit))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def pigment_map(
    rgb: np.ndarray,
    blur_kernel: int,
    dark_weight: float,
    color_weight: float,
) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    height, width = arr.shape[:2]
    kernel = odd_kernel(blur_kernel, height, width)
    base = cv2.GaussianBlur(arr, (kernel, kernel), 0)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    base_gray = 0.299 * base[:, :, 0] + 0.587 * base[:, :, 1] + 0.114 * base[:, :, 2]
    dark = np.maximum(base_gray - gray, 0.0)
    color = np.mean(np.abs(arr - base), axis=2)
    return normalize_map(float(dark_weight) * dark + float(color_weight) * color)


def heat_overlay(image: Image.Image, heat: np.ndarray, alpha: float = 0.48) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    heat_u8 = (normalize_map(heat) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    out = (rgb.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def gray_view(values: np.ndarray) -> Image.Image:
    arr = (normalize_map(values) * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def fit_cell(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (245, 245, 245))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def map_mass_in_top_region(values: np.ndarray, selector: np.ndarray, top_fraction: float = 0.10) -> float:
    selector = normalize_map(selector)
    threshold = float(np.quantile(selector.reshape(-1), 1.0 - top_fraction))
    mask = selector >= threshold
    values = normalize_map(values)
    return float(values[mask].sum() / max(float(values.sum()), 1e-8))


def cosine_map(a: np.ndarray, b: np.ndarray) -> float:
    a = normalize_map(a).reshape(-1)
    b = normalize_map(b).reshape(-1)
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def run_attention(cfg, model, cases: list[dict[str, str]], device_id: str) -> list[np.ndarray]:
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
        for case in cases:
            image = Image.open(case["path"]).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            camids = torch.zeros(1, dtype=torch.long, device=device)
            viewids = torch.zeros(1, dtype=torch.long, device=device)
            prepare_adafreq_attention_cache()
            _ = model(tensor, cam_label=camids, view_label=viewids)
            attn = extract_adafreq_attention()
            if attn is None:
                raise RuntimeError(f"Could not extract AdaFreq attention for {case['path']}")
            maps.append(attention_to_image(attn[0], model, cfg, image.size))
    return maps


def adafreq_high_branch_maps(cfg, cases: list[dict[str, str]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    from processor.high_fre import HighFrequencyFilter

    try:
        hf_filter = HighFrequencyFilter(cfg)
    except TypeError:
        # Original AdaFreq uses a no-argument filter; patched variants accept cfg.
        hf_filter = HighFrequencyFilter()
    transform = T.Compose(
        [
            T.Resize(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ]
    )
    no_mix_maps: list[np.ndarray] = []
    actual_maps: list[np.ndarray] = []
    for idx, case in enumerate(cases):
        image = Image.open(case["path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).cpu()

        img = tensor[0].permute(1, 2, 0).numpy()
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _low, high_no_mix = hf_filter.get_low_high_f(gray, 0.5, 70)
        no_mix_maps.append(normalize_map(high_no_mix))

        # AdaFreq training uses a random frequency-domain replacement after high-pass.
        # Fix the seed here so the visualization is reproducible while preserving
        # the same operation used by HighFrequencyFilter.apply_filter().
        np.random.seed(2027 + idx)
        actual = hf_filter.apply_filter(tensor)
        if isinstance(actual, tuple):
            actual = actual[0]
        actual_tensor = actual[0]
        actual_arr = actual_tensor.permute(1, 2, 0).numpy()[:, :, 0]
        actual_maps.append(normalize_map(actual_arr))
    return no_mix_maps, actual_maps


def resize_map(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return cv2.resize(values.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC).clip(0.0, 1.0)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = localize_path(args.out_dir, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.case_tsv, repo_root, args.case_group, args.max_cases)
    num_classes = load_num_classes(args.manifest, repo_root)

    cfg, model = build_adafreq_model(
        repo_root,
        args.adafreq_config,
        args.pretrain,
        args.adafreq_weight,
        args.device_id,
        num_classes,
    )
    attention_maps = run_attention(cfg, model, cases, args.device_id)
    adafreq_no_mix_maps, adafreq_actual_maps = adafreq_high_branch_maps(cfg, cases)

    columns = [
        "Original",
        "HFA FFT high",
        "AdaFreq HF no-mix",
        "AdaFreq HF actual",
        "Pigment residual",
        "AdaFreq attention",
        "Attn x AdaHF",
        "Attn x Pigment",
    ]
    cell = args.thumb_size
    label_h = 30
    row_h = cell + label_h
    sheet = Image.new("RGB", (len(columns) * cell, (len(cases) + 1) * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(columns):
        draw.text((col * cell + 5, 8), title, fill=(0, 0, 0))

    stat_rows: list[dict[str, object]] = []
    for idx, (case, attn) in enumerate(zip(cases, attention_maps)):
        image = Image.open(case["path"]).convert("RGB")
        map_size = tuple(cfg.INPUT.SIZE_TRAIN[::-1])
        map_image = image.resize(map_size, Image.Resampling.BILINEAR)
        rgb = np.asarray(map_image)
        high = high_frequency_map(rgb, args.filter_d)
        ada_hf_no_mix = adafreq_no_mix_maps[idx]
        ada_hf_actual = adafreq_actual_maps[idx]
        pigment = pigment_map(
            rgb,
            args.pigment_blur_kernel,
            args.pigment_dark_weight,
            args.pigment_color_weight,
        )
        attn_resized = resize_map(attn, map_image.size)
        attn_x_ada_hf = normalize_map(attn_resized * ada_hf_actual)
        attn_x_pigment = normalize_map(attn_resized * pigment)
        views = [
            image,
            gray_view(high),
            gray_view(ada_hf_no_mix),
            gray_view(ada_hf_actual),
            heat_overlay(map_image, pigment),
            heat_overlay(map_image, attn_resized),
            heat_overlay(map_image, attn_x_ada_hf),
            heat_overlay(map_image, attn_x_pigment),
        ]
        y = (idx + 1) * row_h
        draw.text(
            (5, y + 8),
            f"{idx:02d} {case['pid']} R={case.get('reliability', '')} C={case.get('connectivity', '')}",
            fill=(0, 0, 0),
        )
        for col, view in enumerate(views):
            sheet.paste(fit_cell(view, cell), (col * cell, y + label_h))

        stat_rows.append(
            {
                "case_index": idx,
                "pid": case["pid"],
                "path": case["path"],
                "reliability": case.get("reliability", ""),
                "connectivity": case.get("connectivity", ""),
                "hf_mass_on_pigment_top10": map_mass_in_top_region(high, pigment),
                "adafreq_hf_nomix_mass_on_pigment_top10": map_mass_in_top_region(ada_hf_no_mix, pigment),
                "adafreq_hf_actual_mass_on_pigment_top10": map_mass_in_top_region(ada_hf_actual, pigment),
                "adafreq_attention_mass_on_pigment_top10": map_mass_in_top_region(attn_resized, pigment),
                "adafreq_attention_mass_on_hfa_hf_top10": map_mass_in_top_region(attn_resized, high),
                "adafreq_attention_mass_on_adafreq_hf_top10": map_mass_in_top_region(attn_resized, ada_hf_actual),
                "cos_attention_pigment": cosine_map(attn_resized, pigment),
                "cos_hf_pigment": cosine_map(high, pigment),
                "cos_adafreq_hf_nomix_pigment": cosine_map(ada_hf_no_mix, pigment),
                "cos_adafreq_hf_actual_pigment": cosine_map(ada_hf_actual, pigment),
                "cos_attention_hfa_hf": cosine_map(attn_resized, high),
                "cos_attention_adafreq_hf": cosine_map(attn_resized, ada_hf_actual),
            }
        )

    sheet_path = out_dir / "wogan_adafreq_pigment_attention_cases.jpg"
    sheet.save(sheet_path, quality=95)

    stats_path = out_dir / "wogan_adafreq_pigment_attention_stats.tsv"
    with stats_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stat_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(stat_rows)

    summary = {"num_cases": len(cases), "outputs": {"visual": str(sheet_path), "stats": str(stats_path)}}
    for key in (
        "hf_mass_on_pigment_top10",
        "adafreq_hf_nomix_mass_on_pigment_top10",
        "adafreq_hf_actual_mass_on_pigment_top10",
        "adafreq_attention_mass_on_pigment_top10",
        "adafreq_attention_mass_on_hfa_hf_top10",
        "adafreq_attention_mass_on_adafreq_hf_top10",
        "cos_attention_pigment",
        "cos_hf_pigment",
        "cos_adafreq_hf_nomix_pigment",
        "cos_adafreq_hf_actual_pigment",
        "cos_attention_hfa_hf",
        "cos_attention_adafreq_hf",
    ):
        vals = np.asarray([float(row[key]) for row in stat_rows], dtype=np.float32)
        summary[f"{key}_mean"] = float(vals.mean())
        summary[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    report_path = out_dir / "visualization_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
