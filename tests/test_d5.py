"""Unit tests for ML13 official DenseNet-121 pipeline (D1 -> D5) and locked deployment contract."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import densenet_multitask as mt
from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES, PortableMetadataEncoder
CFG_PATH = ROOT / "models" / "locked_deployment_config.json"
CKPT_S75 = ROOT / "models" / "densenet_d1_d5" / "checkpoints" / "D4_s75.pt"
DATA = ROOT.parent / "archive"


def test_d1_to_d5_parameter_breakdown_and_freezing():
    m_ss = mt.DenseNetMultiScaleMultiTask(use_metadata=True, use_multiscale=False, use_multitask=True, pretrained=False)
    m_ms = mt.DenseNetMultiScaleMultiTask(use_metadata=True, use_multiscale=True, use_multitask=True, pretrained=False)
    assert mt.CLASS_NAMES == CLASS_NAMES and set(mt.MALIGNANT_INDICES) == set(MALIGNANT_INDICES)

    bd_ss = mt.parameter_breakdown(m_ss)
    bd_ms = mt.parameter_breakdown(m_ms)
    assert bd_ss["Backbone (DenseNet-121)"] == 6953856
    assert bd_ss["Tong tham so"] == 7230441
    assert bd_ms["Multi-Scale Proj (DB2/3/4)"] == 328832
    assert bd_ms["Tong tham so"] == 7395433
    assert 3 * bd_ms["Tong tham so"] == 22186299

    m_ms.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in m_ms.features.parameters())
    assert all(p.requires_grad for p in m_ms.shared_fc.parameters())


def test_locked_d5_config_contract():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["classes"] == CLASS_NAMES
    assert cfg["total_params"] == 22186299
    assert len(cfg["checkpoints"]) == 3
    assert abs(cfg["logit_adjustment_tau"] - 0.20) < 1e-9
    for mode_key in ("accurate_tta4", "fast_single"):
        m = cfg["modes"][mode_key]
        assert 0.25 < m["T_star"] < 3.0
        assert set(m["policies"].keys()) == {"P1", "P2", "P3", "P4"}
        # Threshold ordering: P1 > P3 > P2 > P4 (or P1 >= P2, P3 >= P4)
        assert m["policies"]["P1"]["threshold"] >= m["policies"]["P2"]["threshold"]
        assert m["policies"]["P3"]["threshold"] >= m["policies"]["P4"]["threshold"]


@pytest.mark.skipif(
    not (CKPT_S75.exists() and (DATA / "labels.csv").exists()),
    reason="Requires local D4_s75 checkpoint and ISIC archive",
)
def test_d4_forward_and_multiscale_gradcam():
    torch.set_num_threads(2)
    net = mt.load_model(CKPT_S75, "cpu", use_multiscale=True)
    val, _, encode = mt.prepare(DATA)
    row = val.iloc[0]
    meta = encode(val.iloc[:1])
    enc = PortableMetadataEncoder.from_json(ROOT / "models" / "meta_preprocessor_params.json")
    np.testing.assert_allclose(meta[0], enc.transform_single(row.age_approx, row.sex, row.anatom_site_general))

    img = mt.image_tensor([DATA / row.image_path], "cpu")
    with torch.no_grad():
        lc, lr = net(img, mt.tensor(meta))
    assert lc.shape == (1, 8) and lr.shape == (1,)
    cam = mt.gradcam(net, img, mt.tensor(meta), int(lc.argmax(1).item()))
    assert cam.shape == (224, 224) and 0.0 <= cam.min() <= cam.max() <= 1.0
