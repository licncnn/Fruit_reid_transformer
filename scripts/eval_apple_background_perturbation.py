from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


@dataclass(frozen=True)
class Perturbation:
    group: str
    name: str
    color: tuple[int, int, int] | None = None
    noise_std: float = 0.0
    texture_strength: float = 0.0
    texture_kind: str = "none"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apple background-only perturbation robustness evaluation.")
    parser.add_argument("--framework", choices=("rottrans", "adafreq"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/root/Fruit_reid_transformer"))
    parser.add_argument("--config-file", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--split", default="normal", choices=("normal", "hard", "mixed"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device-id", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--perturb-scope",
        choices=("both", "query"),
        default="both",
        help="Apply perturbations to both query/gallery, or query only while keeping gallery clean.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def perturbations() -> list[Perturbation]:
    return [
        Perturbation("clean", "BG-0"),
        Perturbation("color", "BG-color-light", color=(238, 240, 236)),
        Perturbation("color", "BG-color-medium", color=(226, 231, 242)),
        Perturbation("noise", "BG-noise-low", noise_std=8.0),
        Perturbation("noise", "BG-noise-mid", noise_std=18.0),
        Perturbation("noise", "BG-noise-high", noise_std=32.0),
        Perturbation("texture", "BG-texture-light", texture_strength=10.0, texture_kind="paper"),
        Perturbation("texture", "BG-texture-medium", texture_strength=22.0, texture_kind="grid"),
        Perturbation("texture", "BG-texture-strong", texture_strength=36.0, texture_kind="grid"),
    ]


def _white_background_mask(arr: np.ndarray) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    min_channel = arr_f.min(axis=2)
    max_channel = arr_f.max(axis=2)
    saturation = max_channel - min_channel
    return (min_channel > 205.0) & (saturation < 36.0)


def _stable_rng(seed: int, variant: str, path: str) -> np.random.Generator:
    token = f"{seed}:{variant}:{path}".encode("utf-8", errors="ignore")
    value = np.frombuffer(token, dtype=np.uint8).astype(np.uint32)
    mixed = int((value * np.arange(1, len(value) + 1, dtype=np.uint32)).sum() % (2**32 - 1))
    return np.random.default_rng(mixed)


def _texture(shape: tuple[int, int], perturbation: Perturbation, rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    if perturbation.texture_kind == "grid":
        grid = (((xx % 18) < 2) | ((yy % 18) < 2)).astype(np.float32)
        wave = np.sin(xx / 5.5) + np.cos(yy / 7.0)
        tex = grid * 1.3 + wave * 0.25
    else:
        wave = np.sin((xx + yy) / 9.0) + np.cos((xx - yy) / 13.0)
        paper = rng.normal(0.0, 0.45, size=(h, w))
        tex = wave * 0.35 + paper
    tex = tex - tex.mean()
    denom = max(float(np.abs(tex).max()), 1e-6)
    return (tex / denom * perturbation.texture_strength).astype(np.float32)


def apply_background_perturbation(image: Image.Image, perturbation: Perturbation, seed: int, path: str) -> Image.Image:
    image = image.convert("RGB")
    if perturbation.name == "BG-0":
        return image

    arr = np.asarray(image).astype(np.float32).copy()
    mask = _white_background_mask(arr.astype(np.uint8))
    if not np.any(mask):
        return image

    rng = _stable_rng(seed, perturbation.name, path)
    if perturbation.color is not None:
        target = np.asarray(perturbation.color, dtype=np.float32)
        arr[mask] = target
    elif perturbation.noise_std > 0:
        noise = rng.normal(0.0, perturbation.noise_std, size=arr.shape).astype(np.float32)
        arr[mask] = arr[mask] + noise[mask]
    elif perturbation.texture_strength > 0:
        tex = _texture(mask.shape, perturbation, rng)
        for channel in range(3):
            arr[:, :, channel][mask] = arr[:, :, channel][mask] + tex[mask]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class BackgroundPerturbTransform:
    def __init__(
        self,
        size: tuple[int, int],
        mean: list[float],
        std: list[float],
        perturbation: Perturbation,
        seed: int,
        clean_gallery: bool = False,
        num_query: int = 0,
    ):
        self.resize = T.Resize(size)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=mean, std=std)
        self.perturbation = perturbation
        self.clean = Perturbation("clean", "BG-0")
        self.seed = seed
        self.clean_gallery = clean_gallery
        self.num_query = num_query

    def __call__(self, image: Image.Image, path: str = "", index: int = 0) -> torch.Tensor:
        image = self.resize(image)
        perturbation = self.perturbation
        if self.clean_gallery and index >= self.num_query:
            perturbation = self.clean
        image = apply_background_perturbation(image, perturbation, self.seed, path)
        return self.normalize(self.to_tensor(image))


class PathAwareImageDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform: BackgroundPerturbTransform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int):
        path, pid, camid, viewid = self.dataset[index]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image, path, index)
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


@torch.no_grad()
def evaluate_one(cfg, make_model, dataset, args: argparse.Namespace, perturbation: Perturbation) -> dict[str, float]:
    from utils.metrics import R1_mAP_eval

    num_classes = dataset.num_train_pids
    model = make_model(cfg, num_class=num_classes, camera_num=dataset.num_train_cams, view_num=dataset.num_train_vids)
    model.load_param(str(args.weight))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    transform = BackgroundPerturbTransform(
        tuple(cfg.INPUT.SIZE_TEST),
        list(cfg.INPUT.PIXEL_MEAN),
        list(cfg.INPUT.PIXEL_STD),
        perturbation,
        args.seed,
        clean_gallery=args.perturb_scope == "query",
        num_query=len(dataset.query),
    )
    val_set = PathAwareImageDataset(dataset.query + dataset.gallery, transform)
    loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    evaluator = R1_mAP_eval(len(dataset.query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    evaluator.reset()
    for img, pid, camid, camids, viewids, _paths in loader:
        img = img.to(device)
        camids = camids.to(device)
        viewids = viewids.to(device)
        feat = model(img, cam_label=camids, view_label=viewids)
        evaluator.update((feat, pid, camid))

    cmc, mAP, minp, _, _, _, _, _ = evaluator.compute()
    return {
        "num_query": len(dataset.query),
        "num_gallery": len(dataset.gallery),
        "num_query_ids": dataset.num_query_pids,
        "num_gallery_ids": dataset.num_gallery_pids,
        "mAP": float(mAP),
        "mINP": float(minp),
        "rank1": float(cmc[0]),
        "rank5": float(cmc[min(4, len(cmc) - 1)]),
        "rank10": float(cmc[min(9, len(cmc) - 1)]),
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)

    framework_dir = "RotTrans" if args.framework == "rottrans" else "AdaFreq"
    framework_root = args.repo_root / "third_party" / framework_dir
    sys.path.insert(0, str(framework_root.resolve()))

    from config import cfg
    from datasets.apple_manifest_reid import AppleManifestReID
    from model import make_model

    cfg.merge_from_file(str(args.config_file))
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.MODEL.DEVICE_ID = str(args.device_id)
    cfg.MODEL.PRETRAIN_PATH = str(args.pretrain)
    cfg.DATASETS.EVAL_SPLIT = args.split
    cfg.DATASETS.SPLIT_FILE = str(args.manifest.resolve())
    cfg.TEST.IMS_PER_BATCH = args.batch_size
    cfg.TEST.WEIGHT = str(args.weight)
    cfg.freeze()

    dataset = AppleManifestReID(root="", split_file=str(args.manifest.resolve()), eval_split=args.split)

    rows = []
    clean_metrics = None
    for perturbation in perturbations():
        metrics = evaluate_one(cfg, make_model, dataset, args, perturbation)
        if perturbation.name == "BG-0":
            clean_metrics = metrics
        if clean_metrics is None:
            raise RuntimeError("BG-0 must be evaluated before perturbations")
        row = {
            "group": perturbation.group,
            "perturbation": perturbation.name,
            "split": args.split,
            **metrics,
            "mAP_drop": float(clean_metrics["mAP"] - metrics["mAP"]),
            "rank1_drop": float(clean_metrics["rank1"] - metrics["rank1"]),
            "mINP_drop": float(clean_metrics["mINP"] - metrics["mINP"]),
        }
        rows.append(row)
        print(
            "{name}: mAP={mAP:.2%} drop={drop:.2%} Rank-1={rank1:.2%} mINP={minp:.2%}".format(
                name=perturbation.name,
                mAP=metrics["mAP"],
                drop=row["mAP_drop"],
                rank1=metrics["rank1"],
                minp=metrics["mINP"],
            )
        )

    payload = {
        "config": {
            "framework": args.framework,
            "config_file": str(args.config_file),
            "manifest": str(args.manifest),
            "weight": str(args.weight),
            "pretrain": str(args.pretrain),
            "split": args.split,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "perturb_scope": args.perturb_scope,
            "opts": args.opts,
        },
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
