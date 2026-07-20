import json
from pathlib import Path

from scripts.build_wildlife_manifest import build_manifest_from_records


def test_build_manifest_from_records_splits_ids_and_query_gallery(tmp_path):
    records = []
    for pid in ["a", "b", "c", "d"]:
        for index in range(4):
            image_path = tmp_path / f"{pid}_{index}.jpg"
            image_path.write_bytes(b"fake")
            records.append({"path": str(image_path), "pid": pid})

    payload = build_manifest_from_records(
        records,
        dataset_name="toy",
        seed=7,
        train_ratio=0.5,
        gallery_shots=1,
        domain="toy",
    )

    train_ids = {item["pid"] for item in payload["train"]}
    eval_ids = {
        item["pid"]
        for split in payload["eval"].values()
        for side in split.values()
        for item in side
    }
    gallery = payload["eval"]["toy"]["gallery"]
    query = payload["eval"]["toy"]["query"]

    assert payload["protocol"]["name"] == "wildlife_single_species_reid"
    assert len(train_ids) == 2
    assert train_ids.isdisjoint(eval_ids)
    assert len({item["pid"] for item in gallery}) == 2
    assert all(item["domain"] == "toy" for item in payload["train"] + gallery + query)
    assert len(gallery) == 2
    assert len(query) == 6

    out = tmp_path / "manifest.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["eval"]["toy"]["gallery"][0]["path"]


def test_build_manifest_self_removal_uses_all_eval_images_as_query_and_gallery(tmp_path):
    records = []
    for pid in ["a", "b", "c", "d"]:
        for index in range(4):
            image_path = tmp_path / f"{pid}_{index}.jpg"
            image_path.write_bytes(b"fake")
            records.append({"path": str(image_path), "pid": pid})

    payload = build_manifest_from_records(
        records,
        dataset_name="toy",
        seed=7,
        train_ratio=0.5,
        gallery_shots=1,
        domain="toy",
        eval_protocol="self_removal",
    )

    train_ids = {item["pid"] for item in payload["train"]}
    query = payload["eval"]["toy"]["query"]
    gallery = payload["eval"]["toy"]["gallery"]
    eval_ids = {item["pid"] for item in query + gallery}

    assert payload["protocol"]["eval_protocol"] == "self_removal"
    assert payload["protocol"]["self_removal"] is True
    assert len(train_ids) == 2
    assert train_ids.isdisjoint(eval_ids)
    assert len(query) == 8
    assert len(gallery) == 8
    assert {(item["pid"], item["path"]) for item in query} == {
        (item["pid"], item["path"]) for item in gallery
    }
