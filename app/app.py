"""ML13 · D8 and the E2 reference. Run streamlit run app/app.py."""
from __future__ import annotations

import json
import hashlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES, PortableMetadataEncoder
from src.densenet_multitask import load_model, gradcam
from src.cnn_models import MultimodalSkinNet, ResNetGradCAM, softmax_np

MODELS_DIR = ROOT / "models"
TAB_DIR = ROOT / "reports" / "tables"
FIG_DIR = ROOT / "reports" / "figures"
D8_PATH = Path(os.getenv("ML13_D8", MODELS_DIR / "v4_densenet_private")) / "checkpoints/D8_densenet121_mt_maskcrop.pt"
D8_CONFIG = MODELS_DIR / "d8_config.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """Bridge NumPy -> PyTorch safely even when PyTorch is built against NumPy 1.x on NumPy 2.x."""
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    try:
        return torch.from_numpy(arr32)
    except RuntimeError:
        return torch.tensor(arr32.tolist(), dtype=torch.float32)


def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    t_cpu = t.detach().cpu()
    try:
        return t_cpu.numpy()
    except RuntimeError:
        return np.asarray(t_cpu.tolist(), dtype=np.float32)


def preprocess_rgb_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Exact Resize(224,224) + ImageNet normalization without torchvision ToTensor NumPy bridge."""
    pil_224 = Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)
    arr = np.asarray(pil_224, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))  # (3, 224, 224)
    return _np_to_tensor(chw).unsqueeze(0)

CLASS_VN = {
    "AK": "Dày sừng quang hóa (Tiền ung thư — Chuyển khám)",
    "BCC": "Ung thư tế bào đáy (Ác tính — Chuyển khám)",
    "BKL": "Dày sừng lành tính (Lành tính)",
    "DF": "U xơ da lành tính (Lành tính)",
    "MEL": "Ung thư hắc tố Melanoma (Ác tính — Ưu tiên chuyển khám)",
    "NV": "Nốt ruồi sắc tố (Lành tính)",
    "SCC": "Ung thư tế bào vảy (Ác tính — Chuyển khám)",
    "VASC": "Tổn thương mạch máu (Lành tính)",
}

st.set_page_config(page_title="ML13 — Skin Lesion Triage Demo", layout="wide")


@st.cache_resource
def load_locked_system(model_name):
    cfg_path = D8_CONFIG if model_name == "D8" else MODELS_DIR / "locked_deployment_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta_enc = PortableMetadataEncoder.from_json(MODELS_DIR / "meta_preprocessor_params.json")
    meta_dim = meta_enc.dim
    if model_name == "D8":
        if cfg["classes"] != CLASS_NAMES or cfg["sha256"] != hashlib.sha256(D8_PATH.read_bytes()).hexdigest():
            raise ValueError("Checkpoint hoặc thứ tự lớp khác với notebook 04. Hãy chạy lại 04.")
        nets = {"D8":load_model(D8_PATH, "cpu")}
        for k, label in zip(["P1","P2","P3","P4"],["Độ nhạy ≥ 90%","Độ nhạy và MEL ≥ 90%","Độ nhạy ≥ 95%","Độ nhạy ≥ 90%, MEL ≥ 95%"]):
            cfg["policies"][k]["label"] = label + " trên Val"
    else:
        m_a1 = MultimodalSkinNet("efficientnet_b0", meta_dim=meta_dim, num_classes=8, use_metadata=False)
        m_a1.load_state_dict(torch.load(MODELS_DIR / "best_A1_effnet_wloss.pt", map_location="cpu"))
        m_a1.eval()

        m_b1 = MultimodalSkinNet("resnet50", meta_dim=meta_dim, num_classes=8, use_metadata=False)
        m_b1.load_state_dict(torch.load(MODELS_DIR / "best_B1_resnet50_wloss.pt", map_location="cpu"))
        m_b1.eval()

        m_d1 = MultimodalSkinNet("resnet50", meta_dim=meta_dim, num_classes=8, use_metadata=True)
        m_d1.load_state_dict(torch.load(MODELS_DIR / "best_D1_multimodal_fusion.pt", map_location="cpu"))
        m_d1.eval()
        nets = {"A1":m_a1, "B1":m_b1, "D1":m_d1}

    # Compact MobileNetV3-Small OOD detector (64 train prototypes)
    ood_bundle = None
    ood_path = MODELS_DIR / "ood_mobilenetv3_reference.npz"
    if ood_path.exists():
        ood_npz = np.load(ood_path)
        ood_net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        ood_net.classifier = torch.nn.Identity()
        ood_net.eval()
        ood_bundle = {
            "net": ood_net,
            "prototypes": ood_npz["prototypes"].astype(np.float32),
            "val_p01": float(ood_npz["val_p01"]),
            "val_p05": float(ood_npz["val_p05"]),
        }

    return cfg, meta_enc, nets, ood_bundle


def compute_ood_score(x_img: torch.Tensor, ood_bundle: dict | None) -> tuple[float | None, str]:
    if ood_bundle is None:
        return None, "unknown"
    with torch.no_grad():
        emb = _tensor_to_np(ood_bundle["net"](x_img))[0]
    emb_n = emb / (np.linalg.norm(emb) + 1e-12)
    sim = float((emb_n @ ood_bundle["prototypes"].T).max())
    if sim < ood_bundle["val_p01"]:
        return sim, "ood_reject"
    if sim < ood_bundle["val_p05"]:
        return sim, "ood_borderline"
    return sim, "in_domain"


def predict_single(rgb: np.ndarray, age: float | None, sex: str, site: str, policy_key: str):
    """Run selected model with mandatory TTA-4 (matching locked T* & thresholds)."""
    cfg, meta_enc, nets, ood_bundle = load_locked_system(model_name)
    x_meta = _np_to_tensor(meta_enc.transform_single(age, sex, site)).unsqueeze(0)
    if model_name == "D8":
        rgb = cv2.resize(rgb, (224,224), interpolation=cv2.INTER_LINEAR)
    x_img = preprocess_rgb_to_tensor(rgb)

    ood_sim, ood_status = compute_ood_score(x_img, ood_bundle)

    def _run_tta4(net, xm):
        with torch.no_grad():
            l0 = net(x_img, xm)
            l1 = net(torch.flip(x_img, dims=[3]), xm)
            l2 = net(torch.flip(x_img, dims=[2]), xm)
            l3 = net(torch.flip(x_img, dims=[2, 3]), xm)
            return _tensor_to_np(0.25 * (l0 + l1 + l2 + l3))

    if model_name == "D8":
        with torch.no_grad():
            views = [x_img, x_img.flip(3), x_img.flip(2), x_img.flip(2,3)]
            logits = _tensor_to_np(torch.stack([nets["D8"](v,x_meta)[0] for v in views]).mean(0))
    else:
        w = cfg["ensemble_weights"]
        logits = (
            w["A1"] * _run_tta4(nets["A1"], x_meta)
            + w["B1"] * _run_tta4(nets["B1"], x_meta)
            + w["D1"] * _run_tta4(nets["D1"], x_meta)
        )
    T = float(cfg["temperature"])
    probs = softmax_np(logits, temperature=T)[0]
    p_mal = float(probs[MALIGNANT_INDICES].sum())
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    max_p = float(np.max(probs))
    top_idx = int(np.argmax(probs))

    if model_name == "D8":
        cam_224 = gradcam(nets["D8"], x_img, x_meta, top_idx)
    else:
        gcam = ResNetGradCAM(nets["D1"])
        cam_224 = gcam.generate(x_img, x_meta, target_class=top_idx)
        gcam.close()

    th = float(cfg["policies"][policy_key]["threshold"])
    refer = p_mal >= th
    uncertain = (max_p < 0.40) or (entropy > 1.55)
    return {
        "probs": probs,
        "p_mal": p_mal,
        "threshold": th,
        "refer": refer,
        "uncertain": uncertain,
        "entropy": entropy,
        "max_p": max_p,
        "top_idx": top_idx,
        "cam_224": cam_224,
        "ood_sim": ood_sim,
        "ood_status": ood_status,
        "ood_p01": None if ood_bundle is None else ood_bundle["val_p01"],
    }


# Sidebar Navigation
st.sidebar.title("ML13 — Skin Lesion Triage")
st.sidebar.caption("Nghiên cứu học thuật — KHÔNG thay thế bác sĩ chuyên khoa")
model_name = st.sidebar.selectbox("Mô hình", ["D8","E2"] if D8_PATH.exists() and D8_CONFIG.exists() else ["E2","D8"])
if st.session_state.get("last_model") != model_name:
    for key in ("last_out","last_rgb"):
        st.session_state.pop(key,None)
    st.session_state["last_model"] = model_name
st.sidebar.caption("D8 · DenseNet-121 đa nhiệm" if model_name == "D8" else "E2 · Đối chứng 3 CNN")
st.sidebar.caption("Điểm chuyển khám = P(MEL) + P(BCC) + P(SCC) + P(AK)")
MODEL_CARD_PATH = ROOT / "reports" / ("MODEL_CARD.md" if model_name=="D8" else "MODEL_CARD_E2.md")
page = st.sidebar.radio(
    "Chọn trang:",
    ["1. Phân tích & Khuyến nghị chuyển khám", "2. Giải thích Grad-CAM", "3. Hiệu năng Test & Calibration", "4. Model Card & Giới hạn"],
)

try:
    cfg, _, _, _ = load_locked_system(model_name)
except Exception as exc:
    st.error(f"Chưa tìm thấy đầy đủ tệp mô hình khóa trong models/: {exc}")
    st.stop()

if page == "1. Phân tích & Khuyến nghị chuyển khám":
    st.title(f"{model_name} · Phân loại tổn thương da và sàng lọc chuyển khám")
    st.warning("Cảnh báo y khoa: Hệ thống chỉ dành cho ảnh **soi da (dermoscopy)** trong phạm vi nghiên cứu, không áp dụng cho ảnh chụp điện thoại thông thường và không thay thế chẩn đoán mô bệnh học.")

    col1, col2 = st.columns([1.0, 1.2])
    with col1:
        up = st.file_uploader("Tải lên ảnh soi da (JPG/PNG)", type=["jpg", "jpeg", "png"])
        age_unknown = st.checkbox("Không rõ tuổi bệnh nhân (mặc định)", value=True)
        age = None if age_unknown else st.slider("Tuổi bệnh nhân (bước 5 năm)", 0, 85, 55, step=5)
        sex = st.selectbox("Giới tính", ["Không rõ", "male", "female"], index=0)
        site = st.selectbox(
            "Vị trí giải phẫu",
            ["Không rõ", "anterior torso", "posterior torso", "lower extremity", "upper extremity", "head/neck", "palms/soles", "oral/genital", "lateral torso"],
            index=0,
        )
        policy_key = st.selectbox(
            "Chính sách ngưỡng chuyển khám (đã khóa trên Val)",
            list(cfg["policies"].keys()),
        )
        policy = cfg['policies'][policy_key]
        st.caption(policy['label'] + ' · t = ' + format(policy['threshold'], '.5f'))
        st.caption("TTA-4 · Nhiệt độ và ngưỡng chọn trên Validation.")

    with col2:
        if up is not None:
            pil_img = Image.open(up).convert("RGB")
            rgb = np.array(pil_img)
            st.image(rgb, caption="Ảnh soi da đầu vào", width=320)
            with st.spinner("Đang kiểm tra ảnh, tính xác suất và Grad-CAM…"):
                out = predict_single(rgb, age, sex, site, policy_key)
            st.session_state["last_rgb"] = rgb
            st.session_state["last_out"] = out

            if out["ood_status"] in {"unknown", "ood_borderline"}:
                st.warning("Chưa chắc chắn. Không xác nhận được ảnh thuộc miền soi da. Không đưa ra quyết định chuyển khám.")
            elif out["ood_status"] == "ood_reject":
                st.error(
                    f"CHƯA CHẮC CHẮN · NGOÀI MIỀN DỮ LIỆU (OOD): Độ tương đồng Cosine = {out['ood_sim']:.3f} "
                    f"< ngưỡng p1% ảnh soi da ({out['ood_p01']:.3f}). Ảnh có thể KHÔNG phải ảnh soi da chuẩn — "
                    f"Không đưa ra quyết định trên ảnh này."
                )
            elif out["refer"]:
                st.error(f"Cờ mô hình: NÊN CHUYỂN KHÁM — Xác suất nhóm ác tính/tiền ung thư = {out['p_mal']*100:.2f}% (ngưỡng t* = {out['threshold']*100:.2f}%)")
            else:
                st.success(f"Dưới ngưỡng mô hình, không loại trừ bệnh — Xác suất nhóm ác tính/tiền ung thư = {out['p_mal']*100:.2f}% (< ngưỡng t* = {out['threshold']*100:.2f}%)")

            if out["ood_status"] == "ood_borderline":
                st.warning(f"Lưu ý biên miền dữ liệu (Cosine = {out['ood_sim']:.3f}): Ảnh ít giống phân phối soi da chuẩn ISIC 2019, cần bác sĩ kiểm tra trực tiếp.")

            if out["uncertain"]:
                st.warning(f"Cảnh báo độ bất định cao (Max Prob = {out['max_p']*100:.1f}%, Entropy = {out['entropy']:.2f}): Cần bác sĩ kiểm tra trực tiếp hoặc chụp lại ảnh soi da chuẩn.")

            order = np.argsort(out["probs"])[::-1]
            top3 = pd.DataFrame([
                {"Lớp": CLASS_NAMES[i], "Diễn giải": CLASS_VN[CLASS_NAMES[i]], "Xác suất (%)": round(float(out["probs"][i]) * 100, 2)}
                for i in order[:3]
            ])
            st.subheader("Top 3 lớp dự đoán (đã hiệu chuẩn Temperature Scaling)")
            st.table(top3)
        else:
            st.info("Hãy tải lên 1 ảnh soi da ở cột bên trái để xem dự đoán và bản đồ nhiệt Grad-CAM.")

elif page == "2. Giải thích Grad-CAM":
    st.title(f"{model_name} · Grad-CAM")
    st.caption("D8 dùng bản đồ đặc trưng cuối của DenseNet-121 trên ảnh không lật. Bản đồ giải thích lớp dự đoán, không phải mặt nạ." if model_name=="D8" else "E2 hiển thị nhánh ResNet-50 D1, trọng số 50%.")
    if "last_out" not in st.session_state:
        st.info("Vui lòng tải ảnh ở Trang 1 trước, hoặc xem biểu đồ phân tích 30 ca sai dưới đây.")
    else:
        rgb = cv2.resize(st.session_state["last_rgb"], (224, 224))
        cam = st.session_state["last_out"]["cam_224"]
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = np.clip(0.58 * rgb + 0.42 * heat, 0, 255).astype(np.uint8)
        c1, c2 = st.columns(2)
        c1.image(rgb, caption="Ảnh soi da 224x224")
        c2.image(overlay, caption=f"Grad-CAM ({model_name}, lớp dự đoán: {CLASS_NAMES[st.session_state['last_out']['top_idx']]})")

    if model_name=="D8":
        for i in range(1,4):
            fp=TAB_DIR/"d8"/f"gradcam_{i}.jpg"
            if fp.exists(): st.image(str(fp))
    else:
        fp=FIG_DIR/"f10_gradcam_error_analysis.png"
        if fp.exists(): st.image(str(fp))

elif page == "3. Hiệu năng Test & Calibration":
    st.title(f"{model_name} · Test và hiệu chỉnh xác suất")
    if model_name=="D8":
        st.caption("P1 dùng tổng xác suất bốn lớp nguy cơ. Các biến thể dùng chung tập Test.")
        for name, title in [("comparison","So với E2"),("bootstrap","Khoảng tin cậy 95%"),("classes","Kết quả 8 lớp"),
                ("policies","Ngưỡng chuyển khám"),("modes","Sum, Head và Blend"),("calibration","Hiệu chỉnh trên Val"),
                ("metadata","Thiếu metadata"),("sources","Nguồn ảnh"),("raw_pairs","Ảnh gốc")]:
            fp=TAB_DIR/"d8"/(name+".csv")
            if fp.exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(fp).round(5),use_container_width=True)
    else:
        for title, fname in [
            ("Bootstrap 95% CI theo lesion_id (2,000 lần) trên Test", "t04_test_bootstrap_ci.csv"),
            ("ROC-AUC, Recall & F1 từng lớp trên Test (8 lớp One-vs-Rest)", "t04e_test_per_class_auc.csv"),
            ("So sánh 4 Chính sách Ngưỡng Chuyển khám trên Test", "t04b_test_policies.csv"),
            ("Đánh giá Domain Shift theo Nguồn ảnh trên Test", "t04c_test_domain_shift.csv"),
            ("Thực nghiệm hậu kiểm Logit Adjustment (chọn tau trên Val)", "t04f_logit_adjustment_ablation.csv"),
            ("Phản thực Metadata & Độ bền khi thiếu Metadata (2,575 ảnh Test)", "t04g_counterfactual_metadata_test.csv"),
            ("Kiểm định định lượng bộ phát hiện OOD cố định (100 ảnh OOD)", "t04h_ood_quantitative_audit.csv"),
            ("Thí nghiệm điểm thưởng: Ảnh gốc ISIC 2019 chưa tiền xử lý vs Ảnh tiền xử lý (280 cặp)", "t04i_raw_vs_preprocessed_test.csv"),
        ]:
            p = TAB_DIR / fname
            if p.exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(p), use_container_width=True)
        for fig_name in ["f08_calibration_reliability.png", "f09_test_cm_and_bootstrap.png", "f11_counterfactual_and_ood_audit.png", "f12_raw_vs_preprocessed_audit.png"]:
            fp = FIG_DIR / fig_name
            if fp.exists():
                st.image(str(fp))


elif page == "4. Model Card & Giới hạn":
    st.title("Model Card & Giới hạn sử dụng lâm sàng")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("Chưa tìm thấy reports/MODEL_CARD.md.")
