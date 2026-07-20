from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFilter


VARIANTS = (
    "original",
    "foreground-white",
    "foreground-gray",
    "foreground-black",
    "foreground-blur",
    "foreground-alpha02",
    "foreground-alpha03",
    "foreground-alpha03-blur",
    "foreground-dilate3-white",
    "foreground-dilate5-white",
    "foreground-feather-white",
    "foreground-dilate3-feather-white",
    "foreground-dilate5-feather-white",
    "background-black-hole",
    "background-gray-fill",
    "background-blur-fill",
    "background-swap",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Wogan masked/background control variants.")
    parser.add_argument("--framework", choices=("rottrans", "adafreq"), default="rottrans")
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--split", default="normal")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device-id", default="0")
    parser.add_argument("--swap-seed", type=int, default=20260625)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["original", "foreground-white", "background-black-hole"])
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def resolve_repo_path(repo_root: Path, value: Path) -> Path:
    return value if value.is_absolute() else repo_root / value


def mask_path_for(image_path: str, image_root: Path, mask_root: Path) -> Path:
    path = Path(image_path)
    try:
        rel = path.resolve().relative_to(image_root.resolve())
        return mask_root / rel.parent / f"{path.stem}.png"
    except ValueError:
        return mask_root / path.parent.name / f"{path.stem}.png"


def read_mask(image: Image.Image, image_path: str, image_root: Path, mask_root: Path, dilate: int = 0) -> Image.Image:
    mask_path = mask_path_for(image_path, image_root, mask_root)
    if mask_path.exists():
        mask = Image.open(mask_path).convert("L").resize(image.size, Image.Resampling.NEAREST)
    else:
        mask = Image.new("L", image.size, 255)
    arr = (np.asarray(mask) > 127).astype(np.uint8)
    if dilate > 0:
        kernel = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
        arr = cv2.dilate(arr, kernel, iterations=1)
    return Image.fromarray((arr * 255).astype(np.uint8), mode="L")


def soften_mask(mask: Image.Image, radius: int = 5) -> Image.Image:
    return mask.convert("L").filter(ImageFilter.GaussianBlur(radius=radius))


def stable_index(path: str, length: int, seed: int) -> int:
    digest = hashlib.md5(f"{seed}|{path}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % max(length, 1)


def masked_composite(
    image: Image.Image,
    mask: Image.Image,
    *,
    foreground_value: Image.Image | tuple[int, int, int] | None = None,
    background_value: Image.Image | tuple[int, int, int] | None = None,
) -> Image.Image:
    image = image.convert("RGB")
    if foreground_value is None:
        foreground = image
    elif isinstance(foreground_value, Image.Image):
        foreground = foreground_value.convert("RGB").resize(image.size)
    else:
        foreground = Image.new("RGB", image.size, foreground_value)
    if background_value is None:
        background = image
    elif isinstance(background_value, Image.Image):
        background = background_value.convert("RGB").resize(image.size)
    else:
        background = Image.new("RGB", image.size, background_value)
    return Image.composite(foreground, background, mask)


def apply_variant(
    image: Image.Image,
    image_path: str,
    *,
    image_root: Path,
    mask_root: Path,
    variant: str,
    background_paths: list[str],
    swap_seed: int,
) -> Image.Image:
    image = image.convert("RGB")
    if variant == "original":
        return image
    dilate = 0
    feather = False
    base_variant = variant
    if variant == "foreground-dilate3-white":
        dilate = 3
        base_variant = "foreground-white"
    elif variant == "foreground-dilate5-white":
        dilate = 5
        base_variant = "foreground-white"
    elif variant == "foreground-feather-white":
        feather = True
        base_variant = "foreground-white"
    elif variant == "foreground-dilate3-feather-white":
        dilate = 3
        feather = True
        base_variant = "foreground-white"
    elif variant == "foreground-dilate5-feather-white":
        dilate = 5
        feather = True
        base_variant = "foreground-white"
    mask = read_mask(image, image_path, image_root, mask_root, dilate=dilate)
    if feather:
        mask = soften_mask(mask)
    gray = (128, 128, 128)
    white = (255, 255, 255)
    black = (0, 0, 0)
    blurred = image.filter(ImageFilter.GaussianBlur(radius=11))

    if base_variant == "foreground-white":
        return masked_composite(image, mask, foreground_value=None, background_value=white)
    if base_variant == "foreground-gray":
        return masked_composite(image, mask, foreground_value=None, background_value=gray)
    if base_variant == "foreground-black":
        return masked_composite(image, mask, foreground_value=None, background_value=black)
    if base_variant == "foreground-blur":
        return masked_composite(image, mask, foreground_value=None, background_value=blurred)
    if base_variant == "foreground-alpha02":
        bg = Image.blend(Image.new("RGB", image.size, gray), image, 0.20)
        return masked_composite(image, mask, foreground_value=None, background_value=bg)
    if base_variant == "foreground-alpha03":
        bg = Image.blend(Image.new("RGB", image.size, gray), image, 0.30)
        return masked_composite(image, mask, foreground_value=None, background_value=bg)
    if base_variant == "foreground-alpha03-blur":
        bg = Image.blend(Image.new("RGB", image.size, gray), blurred, 0.30)
        return masked_composite(image, mask, foreground_value=None, background_value=bg)
    if variant == "background-black-hole":
        return masked_composite(image, mask, foreground_value=black, background_value=None)
    if variant == "background-gray-fill":
        return masked_composite(image, mask, foreground_value=gray, background_value=None)
    if variant == "background-blur-fill":
        return masked_composite(image, mask, foreground_value=blurred, background_value=None)
    if variant == "background-swap":
        idx = stable_index(image_path, len(background_paths), swap_seed)
        if background_paths and background_paths[idx] == image_path and len(background_paths) > 1:
            idx = (idx + 1) % len(background_paths)
        bg_img = Image.open(background_paths[idx]).convert("RGB").resize(image.size, Image.Resampling.BILINEAR)
        bg_mask = read_mask(bg_img, background_paths[idx], image_root, mask_root)
        bg_background = masked_composite(bg_img, bg_mask, foreground_value=gray, background_value=None)
        return masked_composite(image, mask, foreground_value=None, background_value=bg_background)
    raise ValueError(f"unknown variant: {variant}")


class VariantTransform:
    def __init__(self, *, size, mean, std, image_root, mask_root, variant, background_paths, swap_seed):
        self.resize = T.Resize(size)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=mean, std=std)
        self.image_root = image_root
        self.mask_root = mask_root
        self.variant = variant
        self.background_paths = background_paths
        self.swap_seed = swap_seed

    def __call__(self, image: Image.Image, path: str) -> torch.Tensor:
        image = apply_variant(
            image,
            path,
            image_root=self.image_root,
            mask_root=self.mask_root,
            variant=self.variant,
            background_paths=self.background_paths,
            swap_seed=self.swap_seed,
        )
        image = self.resize(image)
        return self.normalize(self.to_tensor(image))


class PathAwareDataset(torch.utils.data.Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, pid, camid, viewid = self.records[index]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image, path)
        return tensor, pid, camid, camid, viewid, path


def collate_fn(batch):
    imgs, pids, camids, camids_tensor, viewids, paths = zip(*batch)
    return (
        torch.stack(imgs, dim=0),
        np.asarray(pids),
        np.asarray(camids),
        torch.tensor(camids_tensor, dtype=torch.int64),
        torch.tensor(viewids, dtype=torch.int64),
        paths,
    )


def is_self_removal_dataset(dataset) -> bool:
    return {(str(path), int(pid)) for path, pid, _c, _v in dataset.query} == {
        (str(path), int(pid)) for path, pid, _c, _v in dataset.gallery
    }


def compute_self_removal_metrics(distmat: np.ndarray, pids: list[int], max_rank: int = 50) -> dict[str, float]:
    ranked = np.argsort(distmat.copy(), axis=1)
    pids_array = np.asarray(pids)
    cmc_rows = []
    aps = []
    inps = []
    removed = 0
    for query_index in range(distmat.shape[0]):
        order = ranked[query_index]
        before = len(order)
        order = order[order != query_index]
        removed += before - len(order)
        matches = (pids_array[order] == pids_array[query_index]).astype(np.int32)
        if not np.any(matches):
            continue
        cumulative = matches.cumsum()
        positive_indexes = np.where(matches == 1)[0]
        hardest_positive = int(np.max(positive_indexes))
        inps.append(float(cumulative[hardest_positive] / (hardest_positive + 1.0)))
        precision_at_k = cumulative / (np.arange(1, len(matches) + 1) * 1.0)
        aps.append(float((precision_at_k * matches).sum() / matches.sum()))
        cmc = cumulative.copy()
        cmc[cmc > 1] = 1
        if len(cmc) < max_rank:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        cmc_rows.append(cmc[:max_rank])
    if not cmc_rows:
        raise RuntimeError("No valid self-removal queries")
    cmc_mean = np.asarray(cmc_rows, dtype=np.float32).mean(axis=0)
    return {
        "valid_queries": float(len(cmc_rows)),
        "same_image_removed": float(removed),
        "mAP": float(np.mean(aps)),
        "rank1": float(cmc_mean[0]),
        "mINP": float(np.mean(inps)),
        "rank5": float(cmc_mean[min(4, len(cmc_mean) - 1)]),
        "rank10": float(cmc_mean[min(9, len(cmc_mean) - 1)]),
    }


@torch.no_grad()
def evaluate_variant(cfg, make_model, dataset, args: argparse.Namespace, variant: str) -> dict[str, float]:
    from utils.metrics import R1_mAP_eval

    model = make_model(cfg, num_class=dataset.num_train_pids, camera_num=dataset.num_train_cams, view_num=dataset.num_train_vids)
    model.load_param(str(args.weight))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    self_removal = is_self_removal_dataset(dataset)
    eval_records = dataset.query if self_removal else dataset.query + dataset.gallery
    background_paths = [str(path) for path, _pid, _camid, _viewid in eval_records]
    transform = VariantTransform(
        size=tuple(cfg.INPUT.SIZE_TEST),
        mean=list(cfg.INPUT.PIXEL_MEAN),
        std=list(cfg.INPUT.PIXEL_STD),
        image_root=args.image_root,
        mask_root=args.mask_root,
        variant=variant,
        background_paths=background_paths,
        swap_seed=args.swap_seed,
    )
    loader = torch.utils.data.DataLoader(
        PathAwareDataset(eval_records, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )
    evaluator = None if self_removal else R1_mAP_eval(len(dataset.query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    features = []
    pids = []
    if evaluator is not None:
        evaluator.reset()
    for images, pid, camid, camids, viewids, _paths in loader:
        images = images.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(images, cam_label=camids, view_label=viewids)
        if self_removal:
            feat = torch.nn.functional.normalize(feat, dim=1, p=2)
            features.append(feat.cpu())
            pids.extend([int(value) for value in pid])
        else:
            evaluator.update((feat, pid, camid))
    if self_removal:
        feat_matrix = torch.cat(features, dim=0)
        distmat = (
            torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix))
            + torch.pow(feat_matrix, 2).sum(dim=1, keepdim=True).expand(len(feat_matrix), len(feat_matrix)).t()
        )
        distmat.addmm_(feat_matrix, feat_matrix.t(), beta=1, alpha=-2)
        metrics = compute_self_removal_metrics(distmat.numpy(), pids)
        result = {
            "variant": variant,
            "eval_mode": "self-removal",
            "num_query": len(eval_records),
            "num_gallery": len(eval_records) - 1,
            "same_image_removed": metrics["same_image_removed"],
            "mAP": metrics["mAP"],
            "rank1": metrics["rank1"],
            "mINP": metrics["mINP"],
            "rank5": metrics["rank5"],
            "rank10": metrics["rank10"],
        }
    else:
        cmc, mAP, minp, *_ = evaluator.compute()
        result = {
            "variant": variant,
            "eval_mode": "normal",
            "num_query": len(dataset.query),
            "num_gallery": len(dataset.gallery),
            "same_image_removed": 0.0,
            "mAP": float(mAP),
            "rank1": float(cmc[0]),
            "mINP": float(minp),
            "rank5": float(cmc[min(4, len(cmc) - 1)]),
            "rank10": float(cmc[min(9, len(cmc) - 1)]),
        }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "variant",
        "eval_mode",
        "num_query",
        "num_gallery",
        "same_image_removed",
        "mAP",
        "rank1",
        "mINP",
        "rank5",
        "rank10",
        "mAP_drop",
        "rank1_drop",
        "mINP_drop",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    args.repo_root = args.repo_root.resolve()
    args.config_file = resolve_repo_path(args.repo_root, args.config_file)
    args.manifest = resolve_repo_path(args.repo_root, args.manifest)
    args.image_root = resolve_repo_path(args.repo_root, args.image_root)
    args.mask_root = resolve_repo_path(args.repo_root, args.mask_root)
    args.weight = resolve_repo_path(args.repo_root, args.weight)
    args.pretrain = resolve_repo_path(args.repo_root, args.pretrain)
    args.out = resolve_repo_path(args.repo_root, args.out)
    for variant in args.variants:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant}; choices={VARIANTS}")

    framework_dir = "RotTrans" if args.framework == "rottrans" else "AdaFreq"
    sys.path.insert(0, str((args.repo_root / "third_party" / framework_dir).resolve()))
    from config import cfg
    from datasets.apple_manifest_reid import AppleManifestReID
    from model import make_model

    cfg.merge_from_file(str(args.config_file))
    opts = list(args.opts)
    if opts and opts[0] == "--":
        opts = opts[1:]
    if opts:
        cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.DATASETS.EVAL_SPLIT = args.split
    cfg.DATASETS.SPLIT_FILE = str(args.manifest)
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.TEST.IMS_PER_BATCH = int(args.batch_size)
    cfg.freeze()

    dataset = AppleManifestReID(root="", split_file=str(args.manifest), eval_split=args.split)
    rows = []
    clean = None
    for variant in args.variants:
        metrics = evaluate_variant(cfg, make_model, dataset, args, variant)
        if clean is None:
            clean = metrics
        metrics["mAP_drop"] = clean["mAP"] - metrics["mAP"]
        metrics["rank1_drop"] = clean["rank1"] - metrics["rank1"]
        metrics["mINP_drop"] = clean["mINP"] - metrics["mINP"]
        scaled = {
            key: (value * 100.0 if key in {"mAP", "rank1", "mINP", "rank5", "rank10", "mAP_drop", "rank1_drop", "mINP_drop"} else value)
            for key, value in metrics.items()
        }
        rows.append(scaled)
        print(f"{variant}: mAP={scaled['mAP']:.2f} Rank-1={scaled['rank1']:.2f} mINP={scaled['mINP']:.2f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out.with_suffix(".tsv"), rows)
    args.out.write_text(
        json.dumps(
            {
                "config": {
                    "manifest": str(args.manifest),
                    "weight": str(args.weight),
                    "split": args.split,
                    "image_root": str(args.image_root),
                    "mask_root": str(args.mask_root),
                    "variants": args.variants,
                    "swap_seed": args.swap_seed,
                },
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(args.out.with_suffix(".tsv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
