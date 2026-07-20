from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rottrans_jpm_rotation_switch_defaults_to_existing_behavior():
    defaults = (
        REPO_ROOT / "third_party/RotTrans/config/defaults.py"
    ).read_text(encoding="utf-8")

    assert "_C.MODEL.JPM_ROTATION = True" in defaults


def test_rottrans_jpm_rotation_switch_exposes_transreid_jpm_path():
    source = (
        REPO_ROOT / "third_party/RotTrans/model/make_model.py"
    ).read_text(encoding="utf-8")

    assert "self.use_jpm_rotation" in source
    assert "if not self.use_jpm_rotation:" in source
    assert "self.divide_length = cfg.MODEL.DEVIDE_LENGTH" in source
    assert "local_feat_4" in source
    assert "return self._forward_transreid_jpm" in source
