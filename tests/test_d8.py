"""D8 architecture, threshold contract, and checkpoint parity with 03c."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import densenet_multitask as mt
from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES, PortableMetadataEncoder

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "models/v4_densenet_private"
CKPT = ART / "checkpoints/D8_densenet121_mt_maskcrop.pt"
DATA = ROOT.parent / "archive"


def test_d8_dimensions_and_freezing():
    net = mt.DenseNetMultiScaleMultiTask(use_metadata=True, use_multitask=True, pretrained=False)
    assert mt.CLASS_NAMES == CLASS_NAMES and set(mt.MALIGNANT_INDICES) == set(MALIGNANT_INDICES)
    assert net.shared_fc[1].in_features == 1056
    assert net.cls_head.out_features == 8 and net.risk_head.out_features == 1
    assert sum(p.numel() for p in net.parameters()) == 7230441
    net.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in net.features.parameters())
    assert all(p.requires_grad for p in net.shared_fc.parameters())


def test_validation_contract():
    cfg = json.loads((ROOT / "models/d8_config.json").read_text(encoding="utf-8"))
    assert cfg["classes"] == CLASS_NAMES and cfg["primary"] == "Sum"
    assert cfg["policies"]["P1"] == cfg["modes"]["Sum"]
    for key, target in zip(["P1", "P2", "P3", "P4"], [0.9, 0.9, 0.95, 0.9]):
        assert cfg["policies"][key]["val_sens"] >= target
    assert cfg["policies"]["P2"]["val_mel"] >= 0.9
    assert cfg["policies"]["P4"]["val_mel"] >= 0.95


@pytest.mark.skipif(
    not (CKPT.exists() and (DATA / "labels.csv").exists()), reason="Requires local checkpoint and ISIC"
)
def test_full_unknown_parity_and_gradcam():
    torch.set_num_threads(2)
    net = mt.load_model(CKPT, "cpu")
    val, _, encode = mt.prepare(DATA)
    example = val.iloc[:1]
    row = example.iloc[0]
    path = DATA / row.image_path
    meta = encode(example)
    enc = PortableMetadataEncoder.from_json(ROOT / "models/meta_preprocessor_params.json")
    np.testing.assert_allclose(
        meta[0], enc.transform_single(row.age_approx, row.sex, row.anatom_site_general)
    )
    scores = mt.infer(net, [path], meta, "cpu")
    assert scores.shape == (2, 1, 9)
    img = mt.image_tensor([path], "cpu")
    with torch.no_grad():
        for i, m in enumerate([mt.tensor(meta), net.unk_meta_vec[None]]):
            views = [img, img.flip(2), img.flip(3), img.flip(2, 3)]
            outputs = [net(x, m) for x in views]
            direct = torch.stack([torch.cat([a, b[:, None]], 1) for a, b in outputs]).mean(0)
            np.testing.assert_allclose(scores[i], direct.tolist(), atol=1e-4)
    cam = mt.gradcam(net, img, mt.tensor(meta), scores[0, 0, :8].argmax())
    assert cam.shape == (224, 224) and 0 <= cam.min() <= cam.max() <= 1
