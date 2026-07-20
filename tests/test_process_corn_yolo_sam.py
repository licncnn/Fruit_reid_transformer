from pathlib import Path

from PIL import Image

from scripts.process_corn_yolo_sam import (
    Detection,
    assign_detections_to_ids,
    parse_pair_folder_name,
    process_pair_folder_with_detections,
)


def test_parse_pair_folder_name_extracts_corn_ids():
    assert parse_pair_folder_name("corn13-14") == ("corn13", "corn14")
    assert parse_pair_folder_name("corn4-5") == ("corn4", "corn5")


def test_assign_detections_to_ids_sorts_by_horizontal_position():
    detections = [
        Detection(box_xyxy=(70, 5, 95, 80), score=0.90, label="corn"),
        Detection(box_xyxy=(5, 5, 35, 80), score=0.85, label="corn"),
    ]

    assigned = assign_detections_to_ids(detections, ("corn13", "corn14"))

    assert [item.corn_id for item in assigned] == ["corn13", "corn14"]
    assert assigned[0].detection.box_xyxy == (5, 5, 35, 80)
    assert assigned[1].detection.box_xyxy == (70, 5, 95, 80)


def test_process_pair_folder_writes_reid_folders_and_manifest(tmp_path):
    input_root = tmp_path / "input"
    pair_dir = input_root / "corn13-14"
    pair_dir.mkdir(parents=True)
    image_path = pair_dir / "sample.jpg"
    Image.new("RGB", (120, 80), (180, 160, 80)).save(image_path)

    detections_by_image = {
        image_path: [
            Detection(box_xyxy=(70, 5, 112, 75), score=0.93, label="corn"),
            Detection(box_xyxy=(8, 6, 50, 76), score=0.91, label="corn"),
        ]
    }
    out_root = tmp_path / "out"

    records = process_pair_folder_with_detections(
        pair_dir,
        input_root=input_root,
        out_root=out_root,
        detections_by_image=detections_by_image,
        mask_backend="box",
        background="white",
    )

    assert [record["pid"] for record in records] == ["corn13", "corn14"]
    assert (out_root / "images_sam_white" / "corn13" / "sample__corn13.jpg").exists()
    assert (out_root / "images_sam_white" / "corn14" / "sample__corn14.jpg").exists()
    assert (out_root / "images_crop" / "corn13" / "sample__corn13.jpg").exists()
    assert (out_root / "masks" / "corn14" / "sample__corn14.png").exists()
    assert (out_root / "overlays" / "corn13-14" / "sample_overlay.jpg").exists()
    assert all(Path(record["path"]).exists() for record in records)
