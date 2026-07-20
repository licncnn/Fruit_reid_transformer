from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Wogan Top-k and high-frequency mask visual diagnostics.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed1234-dir", type=Path, required=True)
    parser.add_argument("--seed3407-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max-cases", type=int, default=8)
    return parser.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def euclidean_square(qf: np.ndarray, gf: np.ndarray) -> np.ndarray:
    q_norm = np.sum(qf * qf, axis=1, keepdims=True)
    g_norm = np.sum(gf * gf, axis=1, keepdims=True).T
    return (q_norm + g_norm - 2.0 * qf @ gf.T).astype(np.float32)


def split_payload(payload: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    num_query = int(payload["num_query"][0])
    return payload["features"][:num_query], payload["features"][num_query:]


def row_minmax(distmat: np.ndarray) -> np.ndarray:
    row_min = distmat.min(axis=1, keepdims=True)
    row_max = distmat.max(axis=1, keepdims=True)
    return ((distmat - row_min) / np.maximum(row_max - row_min, 1e-12)).astype(np.float32)


def build_query_features(base_dist: np.ndarray, aux_dist: np.ndarray, topk: int = 10) -> np.ndarray:
    base = row_minmax(base_dist)
    aux = row_minmax(aux_dist)
    num_query, num_gallery = base.shape
    k = max(1, min(topk, num_gallery))
    feats = np.zeros((num_query, 8), dtype=np.float32)
    for index in range(num_query):
        base_order = np.argsort(base[index])[:k]
        aux_order = np.argsort(aux[index])[:k]
        base_vals = base[index, base_order]
        aux_vals = aux[index, aux_order]
        base_margin = float(base_vals[1] - base_vals[0]) if len(base_vals) > 1 else 0.0
        aux_margin = float(aux_vals[1] - aux_vals[0]) if len(aux_vals) > 1 else 0.0
        top1_same = 1.0 if int(base_order[0]) == int(aux_order[0]) else 0.0
        overlap = len(set(map(int, base_order)).intersection(map(int, aux_order))) / float(k)
        feats[index] = np.asarray(
            [
                base_margin,
                aux_margin,
                float(base_vals[0]),
                float(aux_vals[0]),
                float(np.std(base_vals)),
                float(np.std(aux_vals)),
                top1_same,
                overlap,
            ],
            dtype=np.float32,
        )
    return feats


def predict_query_alpha(dist_base: np.ndarray, dist_aux: np.ndarray, query_model: dict[str, object]) -> np.ndarray:
    features = build_query_features(dist_base, dist_aux)
    mean = np.asarray(query_model["feature_mean"], dtype=np.float32)
    std = np.asarray(query_model["feature_std"], dtype=np.float32)
    w = np.asarray(query_model["w"], dtype=np.float32)
    b = float(query_model["b"])
    x = (features - mean) / np.maximum(std, 1e-6)
    raw = np.clip(x @ w + b, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)


def load_split_records(manifest: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    split = payload["eval"]["normal"]
    return split["query"], split["gallery"]


def find_cache_pair(run_dir: Path) -> tuple[Path, Path, Path]:
    feature_dir = run_dir / "feature_cache"
    base = next(feature_dir.glob("base_normal_*.npz"))
    aux = next(feature_dir.glob("aux_normal_*.npz"))
    json_path = next(run_dir.glob("*arf_mc.json"))
    return base, aux, json_path


def rank_of_correct(order: np.ndarray, q_pid: str, gallery: list[dict[str, str]]) -> int:
    for rank, gallery_index in enumerate(order, start=1):
        if str(gallery[int(gallery_index)]["pid"]) == q_pid:
            return rank
    return len(order) + 1


def safe_open(path: str, size: int = 128) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image = ImageOpsContain(image, (size, size), color=(245, 245, 245))
    return image


def ImageOpsContain(image: Image.Image, size: tuple[int, int], color=(255, 255, 255)) -> Image.Image:
    result = Image.new("RGB", size, color)
    temp = image.copy()
    temp.thumbnail(size, Image.Resampling.LANCZOS)
    left = (size[0] - temp.width) // 2
    top = (size[1] - temp.height) // 2
    result.paste(temp, (left, top))
    return result


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill=(20, 20, 20)) -> None:
    draw.text(xy, text, fill=fill)


def make_topk_board(
    case: dict[str, object],
    query_records: list[dict[str, str]],
    gallery_records: list[dict[str, str]],
    orders: dict[str, np.ndarray],
    out_path: Path,
    topk: int,
) -> None:
    cell_w = 142
    cell_h = 168
    header_h = 52
    rows = [
        ("RotTrans", "rot", (230, 246, 255)),
        ("AdaFreq seed1234", "ada1234", (255, 236, 232)),
        ("AdaFreq seed3407", "ada3407", (236, 255, 236)),
    ]
    board = Image.new("RGB", (cell_w * (topk + 1), header_h + cell_h * len(rows)), (250, 250, 250))
    draw = ImageDraw.Draw(board)

    q_idx = int(case["q_idx"])
    q = query_records[q_idx]
    header = (
        f"{case['case_type']} | query={q['pid']} | alpha={case['alpha']:.3f} | "
        f"rt_rank={case['rt_rank']} ada1234_rank={case['ada1234_rank']} ada3407_rank={case['ada3407_rank']}"
    )
    draw.rectangle([0, 0, board.width, header_h], fill=(32, 34, 42))
    draw_text(draw, (8, 8), header, fill=(255, 255, 255))
    draw_text(draw, (8, 28), Path(str(q["path"])).name[:110], fill=(220, 220, 220))

    q_img = safe_open(str(q["path"]), size=122)
    for row_idx, (title, key, bg) in enumerate(rows):
        y = header_h + row_idx * cell_h
        draw.rectangle([0, y, board.width, y + cell_h], fill=bg)
        board.paste(q_img, (8, y + 28))
        draw_text(draw, (8, y + 6), f"Query {q['pid']}")
        order = orders[key][q_idx][:topk]
        for col_idx, gallery_index in enumerate(order, start=1):
            x = col_idx * cell_w
            g = gallery_records[int(gallery_index)]
            image = safe_open(str(g["path"]), size=122)
            board.paste(image, (x + 8, y + 28))
            ok = str(g["pid"]) == str(q["pid"])
            label_color = (0, 120, 40) if ok else (180, 30, 30)
            draw_text(draw, (x + 8, y + 6), f"{title} top{col_idx}", fill=(20, 20, 20))
            draw_text(draw, (x + 8, y + 136), str(g["pid"]), fill=label_color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def high_frequency_views(path: str, size: int = 256, keep_ratio: float = 0.5) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, float]:
    original = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    gray = np.asarray(original.convert("L"), dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    center = (size - 1) / 2.0
    dist2 = (yy - center) ** 2 + (xx - center) ** 2
    high_pass = 1.0 - np.exp(-dist2 / (2.0 * 70.0**2))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    high = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass)))
    high = (high - high.min()) / max(float(high.max() - high.min()), 1e-6)

    grid = np.asarray(Image.fromarray((high * 255).astype(np.uint8)).resize((21, 21), Image.Resampling.BOX), dtype=np.float32)
    flat = grid.reshape(-1)
    keep = max(1, min(flat.size, int(math.ceil(flat.size * keep_ratio))))
    threshold = np.partition(flat, flat.size - keep)[flat.size - keep]
    mask_grid = (grid >= threshold).astype(np.uint8)
    connectivity = largest_component_ratio(mask_grid)
    mask = np.asarray(Image.fromarray(mask_grid * 255).resize((size, size), Image.Resampling.NEAREST), dtype=np.float32) / 255.0

    high_img = Image.fromarray((high * 255).astype(np.uint8)).convert("RGB")
    overlay = original.copy()
    red = Image.new("RGB", (size, size), (255, 40, 25))
    alpha = Image.fromarray((mask * 88).astype(np.uint8), mode="L")
    overlay.paste(red, (0, 0), alpha)
    masked = Image.fromarray((high * mask * 255).astype(np.uint8)).convert("RGB")
    return original, high_img, overlay, masked, connectivity


def largest_component_ratio(mask_grid: np.ndarray) -> float:
    total = int(mask_grid.sum())
    if total <= 0:
        return 0.0
    visited = np.zeros_like(mask_grid, dtype=bool)
    best = 0
    height, width = mask_grid.shape
    for y in range(height):
        for x in range(width):
            if visited[y, x] or mask_grid[y, x] == 0:
                continue
            visited[y, x] = True
            queue: deque[tuple[int, int]] = deque([(y, x)])
            count = 0
            while queue:
                cy, cx = queue.popleft()
                count += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and mask_grid[ny, nx] > 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            best = max(best, count)
    return best / float(total)


def make_hf_board(
    case: dict[str, object],
    query_records: list[dict[str, str]],
    gallery_records: list[dict[str, str]],
    orders: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    q_idx = int(case["q_idx"])
    q = query_records[q_idx]
    candidates = [
        ("query", q),
        ("correct gallery", next(g for g in gallery_records if str(g["pid"]) == str(q["pid"]))),
        ("AdaFreq1234 top1", gallery_records[int(orders["ada1234"][q_idx][0])]),
        ("AdaFreq3407 top1", gallery_records[int(orders["ada3407"][q_idx][0])]),
    ]
    panel_w = 136
    panel_h = 164
    row_h = panel_h
    header_h = 46
    board = Image.new("RGB", (panel_w * 4, header_h + row_h * len(candidates)), (250, 250, 250))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, board.width, header_h], fill=(34, 36, 44))
    draw_text(draw, (8, 8), f"HF map/mask | {case['case_type']} | query={q['pid']} | alpha={case['alpha']:.3f}", fill=(255, 255, 255))
    column_titles = ["original", "FFT high", "HF mask overlay", "masked high"]
    for col, title in enumerate(column_titles):
        draw_text(draw, (col * panel_w + 8, 28), title, fill=(230, 230, 230))

    for row, (role, record) in enumerate(candidates):
        y = header_h + row * row_h
        original, high_img, overlay, masked, conn = high_frequency_views(str(record["path"]), size=128)
        views = [original, high_img, overlay, masked]
        for col, image in enumerate(views):
            x = col * panel_w
            board.paste(image, (x + 4, y + 26))
        ok = str(record["pid"]) == str(q["pid"])
        fill = (0, 120, 40) if ok or role == "query" else (180, 30, 30)
        draw_text(draw, (8, y + 4), f"{role}: {record['pid']} conn={conn:.2f}", fill=fill)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def make_contact_sheet(paths: list[Path], out_path: Path, columns: int = 2) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    if not images:
        return
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    rows = int(math.ceil(len(images) / columns))
    sheet = Image.new("RGB", (width * columns, height * rows), (245, 245, 245))
    for idx, image in enumerate(images):
        x = (idx % columns) * width
        y = (idx // columns) * height
        sheet.paste(image, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    query_records, gallery_records = load_split_records(args.manifest)

    base1234_path, aux1234_path, json1234_path = find_cache_pair(args.seed1234_dir)
    _base3407_path, aux3407_path, _json3407_path = find_cache_pair(args.seed3407_dir)

    base_payload = load_npz(base1234_path)
    aux1234_payload = load_npz(aux1234_path)
    aux3407_payload = load_npz(aux3407_path)

    base_qf, base_gf = split_payload(base_payload)
    aux1234_qf, aux1234_gf = split_payload(aux1234_payload)
    aux3407_qf, aux3407_gf = split_payload(aux3407_payload)

    dist_base = euclidean_square(base_qf, base_gf)
    dist_aux1234 = euclidean_square(aux1234_qf, aux1234_gf)
    dist_aux3407 = euclidean_square(aux3407_qf, aux3407_gf)
    orders = {
        "rot": np.argsort(dist_base, axis=1),
        "ada1234": np.argsort(dist_aux1234, axis=1),
        "ada3407": np.argsort(dist_aux3407, axis=1),
    }

    fusion1234 = json.loads(json1234_path.read_text(encoding="utf-8"))
    alpha = predict_query_alpha(dist_base, dist_aux1234, fusion1234["query_model"])

    cases: list[dict[str, object]] = []
    for q_idx, q in enumerate(query_records):
        q_pid = str(q["pid"])
        rt_rank = rank_of_correct(orders["rot"][q_idx], q_pid, gallery_records)
        a1234_rank = rank_of_correct(orders["ada1234"][q_idx], q_pid, gallery_records)
        a3407_rank = rank_of_correct(orders["ada3407"][q_idx], q_pid, gallery_records)
        rt_top1_ok = str(gallery_records[int(orders["rot"][q_idx][0])]["pid"]) == q_pid
        a1234_top1_ok = str(gallery_records[int(orders["ada1234"][q_idx][0])]["pid"]) == q_pid
        a3407_top1_ok = str(gallery_records[int(orders["ada3407"][q_idx][0])]["pid"]) == q_pid
        base_vals = row_minmax(dist_base)[q_idx]
        aux_vals = row_minmax(dist_aux1234)[q_idx]
        aux_order = orders["ada1234"][q_idx]
        aux_margin = float(aux_vals[aux_order[1]] - aux_vals[aux_order[0]]) if len(aux_order) > 1 else 0.0
        cases.append(
            {
                "q_idx": q_idx,
                "query_pid": q_pid,
                "alpha": float(alpha[q_idx]),
                "rt_rank": rt_rank,
                "ada1234_rank": a1234_rank,
                "ada3407_rank": a3407_rank,
                "rt_top1_ok": rt_top1_ok,
                "ada1234_top1_ok": a1234_top1_ok,
                "ada3407_top1_ok": a3407_top1_ok,
                "aux_margin": aux_margin,
                "base_top1_dist": float(base_vals[orders["rot"][q_idx][0]]),
                "aux_top1_dist": float(aux_vals[orders["ada1234"][q_idx][0]]),
            }
        )

    selected: list[dict[str, object]] = []

    def add_cases(case_type: str, pool: list[dict[str, object]], limit: int) -> None:
        seen = {int(item["q_idx"]) for item in selected}
        for item in pool:
            if int(item["q_idx"]) in seen:
                continue
            selected.append({**item, "case_type": case_type})
            seen.add(int(item["q_idx"]))
            if sum(1 for x in selected if x["case_type"] == case_type) >= limit:
                break

    pool_rt_ok_ada_bad = [
        c for c in cases if c["rt_top1_ok"] and not c["ada1234_top1_ok"]
    ]
    pool_rt_ok_ada_bad.sort(key=lambda c: (float(c["alpha"]), -int(c["ada1234_rank"])))
    add_cases("RotTrans correct / AdaFreq1234 wrong", pool_rt_ok_ada_bad, 4)

    pool_ada1234_bad_3407_good = [
        c for c in cases if (not c["ada1234_top1_ok"]) and c["ada3407_top1_ok"]
    ]
    pool_ada1234_bad_3407_good.sort(key=lambda c: (float(c["alpha"]), -float(c["aux_margin"])))
    add_cases("AdaFreq1234 wrong / AdaFreq3407 correct", pool_ada1234_bad_3407_good, 3)

    pool_low_alpha = sorted(cases, key=lambda c: float(c["alpha"]))
    add_cases("lowest learned alpha", pool_low_alpha, 3)

    selected = selected[: args.max_cases]
    topk_paths = []
    hf_paths = []
    for index, case in enumerate(selected, start=1):
        case_prefix = f"{index:02d}_q{int(case['q_idx']):03d}_{case['query_pid']}"
        topk_path = args.out_dir / "topk_cases" / f"{case_prefix}_topk.jpg"
        hf_path = args.out_dir / "hf_mask_cases" / f"{case_prefix}_hf_mask.jpg"
        make_topk_board(case, query_records, gallery_records, orders, topk_path, args.topk)
        make_hf_board(case, query_records, gallery_records, orders, hf_path)
        topk_paths.append(topk_path)
        hf_paths.append(hf_path)

    make_contact_sheet(topk_paths, args.out_dir / "wogan_seed1234_topk_contact.jpg", columns=1)
    make_contact_sheet(hf_paths, args.out_dir / "wogan_seed1234_hf_mask_contact.jpg", columns=1)

    summary_fields = [
        "case_type",
        "q_idx",
        "query_pid",
        "alpha",
        "rt_rank",
        "ada1234_rank",
        "ada3407_rank",
        "rt_top1_ok",
        "ada1234_top1_ok",
        "ada3407_top1_ok",
        "aux_margin",
    ]
    with (args.out_dir / "selected_cases.tsv").open("w", encoding="utf-8") as handle:
        handle.write("\t".join(summary_fields) + "\n")
        for case in selected:
            handle.write("\t".join(str(case.get(field, "")) for field in summary_fields) + "\n")

    alpha_summary = {
        "num_query": len(cases),
        "alpha_min": float(np.min(alpha)),
        "alpha_mean": float(np.mean(alpha)),
        "alpha_median": float(np.median(alpha)),
        "alpha_max": float(np.max(alpha)),
        "rottrans_top1_correct": int(sum(c["rt_top1_ok"] for c in cases)),
        "adafreq1234_top1_correct": int(sum(c["ada1234_top1_ok"] for c in cases)),
        "adafreq3407_top1_correct": int(sum(c["ada3407_top1_ok"] for c in cases)),
    }
    (args.out_dir / "alpha_summary.json").write_text(json.dumps(alpha_summary, indent=2), encoding="utf-8")
    print(json.dumps(alpha_summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
