from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local browser annotator for Wogan dark/color-spot masks.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--image-root", type=Path, default=Path("data/wogan_merged_yolo_bbox_v1/images"))
    parser.add_argument("--case-tsv", type=Path, default=Path("outputs/analysis/wogan_stage50_lab_darkspot/wogan_stage50_darkspot_visual_cases.tsv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/annotations/wogan_darkspot_stage50"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def resolve_image_path(raw: str, repo_root: Path) -> Path:
    text = raw.replace("\\", "/")
    marker = "/Fruit_reid_transformer/"
    if marker in text:
        return (repo_root / text.split(marker, 1)[1]).resolve()
    if text.startswith("/root/Fruit_reid_transformer/"):
        return (repo_root / text[len("/root/Fruit_reid_transformer/") :]).resolve()
    path = Path(text)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def build_cases(repo_root: Path, image_root: Path, case_tsv: Path, limit: int) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    seen = set()
    if case_tsv.exists():
        with case_tsv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                path = resolve_image_path(row["path"], repo_root)
                key = str(path)
                if not path.exists() or key in seen:
                    continue
                seen.add(key)
                cases.append({"pid": row.get("pid", path.parent.name), "path": key, "source": row.get("visual_group", "stage50")})
                if limit and len(cases) >= limit:
                    return cases
    forced = image_root / "wogan_31"
    if forced.exists():
        for path in sorted(forced.iterdir()):
            key = str(path.resolve())
            if path.suffix.lower() not in IMAGE_EXTENSIONS or key in seen:
                continue
            seen.add(key)
            cases.insert(0, {"pid": "wogan_31", "path": key, "source": "forced_wogan31"})
    return cases[:limit] if limit else cases


def rel_safe_name(path: Path, repo_root: Path) -> str:
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        rel = Path(path.parent.name) / path.name
    return "__".join(rel.with_suffix("").parts)


def ensure_index(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = out_dir / "masks"
    meta_dir = out_dir / "metadata"
    mask_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / "annotations.tsv"
    if not index.exists():
        index.write_text(
            "timestamp\tstatus\tpid\timage_path\tmask_path\tmetadata_path\tbrush_size\timage_width\timage_height\n",
            encoding="utf-8",
        )
    return index


class AnnotatorServer(BaseHTTPRequestHandler):
    repo_root: Path
    out_dir: Path
    cases: list[dict[str, str]]

    def send_json(self, payload: object, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self.send_file(Path(__file__).with_name("index.html"))
            return
        if parsed.path == "/api/cases":
            existing = self.load_status()
            payload = []
            for idx, case in enumerate(self.cases):
                status = existing.get(case["path"], {}).get("status", "pending")
                payload.append({**case, "id": idx, "status": status})
            self.send_json({"cases": payload})
            return
        if parsed.path == "/api/image":
            qs = parse_qs(parsed.query)
            idx = int(qs.get("id", ["0"])[0])
            if idx < 0 or idx >= len(self.cases):
                self.send_error(404)
                return
            self.send_file(Path(self.cases[idx]["path"]))
            return
        if parsed.path == "/api/status":
            self.send_json(self.load_status())
            return
        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        idx = int(payload["id"])
        if idx < 0 or idx >= len(self.cases):
            self.send_json({"error": "invalid id"}, status=400)
            return
        case = self.cases[idx]
        image_path = Path(case["path"])
        status = str(payload.get("status", "annotated"))
        brush_size = int(payload.get("brush_size", 18))
        timestamp = datetime.now().isoformat(timespec="seconds")
        safe = rel_safe_name(image_path, self.repo_root)
        mask_path = self.out_dir / "masks" / f"{safe}.png"
        meta_path = self.out_dir / "metadata" / f"{safe}.json"
        width = height = 0
        if status == "annotated":
            data_url = str(payload["mask_png"])
            raw = data_url.split(",", 1)[1] if "," in data_url else data_url
            mask_path.write_bytes(base64.b64decode(raw))
            with Image.open(mask_path) as image:
                width, height = image.size
        else:
            mask_path = Path("")
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except Exception:
                width = height = 0
        meta = {
            "timestamp": timestamp,
            "status": status,
            "pid": case["pid"],
            "image_path": str(image_path),
            "mask_path": str(mask_path) if mask_path else "",
            "brush_size": brush_size,
            "image_width": width,
            "image_height": height,
            "source": case.get("source", ""),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        index = ensure_index(self.out_dir)
        with index.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow([timestamp, status, case["pid"], str(image_path), str(mask_path), str(meta_path), brush_size, width, height])
        self.send_json({"ok": True, "status": status, "mask_path": str(mask_path), "metadata_path": str(meta_path)})

    def load_status(self) -> dict[str, dict[str, str]]:
        index = self.out_dir / "annotations.tsv"
        if not index.exists():
            return {}
        out: dict[str, dict[str, str]] = {}
        with index.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                out[row["image_path"]] = row
        return out


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    image_root = resolve_image_path(str(args.image_root), repo_root)
    case_tsv = resolve_image_path(str(args.case_tsv), repo_root)
    out_dir = resolve_image_path(str(args.out_dir), repo_root)
    ensure_index(out_dir)
    cases = build_cases(repo_root, image_root, case_tsv, args.limit)
    if not cases:
        raise SystemExit("No cases found. Check --case-tsv or --image-root.")
    AnnotatorServer.repo_root = repo_root
    AnnotatorServer.out_dir = out_dir
    AnnotatorServer.cases = cases
    server = ThreadingHTTPServer((args.host, args.port), AnnotatorServer)
    print(f"Serving {len(cases)} cases at http://{args.host}:{args.port}")
    print(f"Annotations: {out_dir}")
    server.serve_forever()


if __name__ == "__main__":
    main()
