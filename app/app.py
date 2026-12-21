"""DermaVision ML13 — 4-Page Clinical Screening & Explainability Demo App (Streamlit).

Loads the exact locked artifacts from Milestone 3 & 4:
- models/meta_preprocessor.joblib
- models/locked_deployment_config.json (locked T*, thresholds P1..P4, ensemble weights)
- models/best_A1_effnet_wloss.pt, best_B1_resnet50_wloss.pt, best_D1_multimodal_fusion.pt

Run:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES
from src.cnn_models import MultimodalSkinNet, ResNetGradCAM, softmax_np

MODELS_DIR = ROOT / "models"
TAB_DIR = ROOT / "reports" / "tables"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_CARD_PATH = ROOT / "reports" / "MODEL_CARD.md"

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

VAL_TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

st.set_page_config(page_title="ML13 — Skin Lesion Triage Demo", layout="wide")


@st.cache_resource
def load_locked_system():
    cfg_path = MODELS_DIR / "locked_deployment_config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    meta_bundle = joblib.load(MODELS_DIR / "meta_preprocessor.joblib")
    meta_pre = meta_bundle["preprocessor"]
    meta_dim = len(meta_pre.get_feature_names_out())

    m_a1 = MultimodalSkinNet("efficientnet_b0", meta_dim=meta_dim, num_classes=8, use_metadata=False)
    m_a1.load_state_dict(torch.load(MODELS_DIR / "best_A1_effnet_wloss.pt", map_location="cpu"))
    m_a1.eval()

    m_b1 = MultimodalSkinNet("resnet50", meta_dim=meta_dim, num_classes=8, use_metadata=False)
    m_b1.load_state_dict(torch.load(MODELS_DIR / "best_B1_resnet50_wloss.pt", map_location="cpu"))
    m_b1.eval()

    m_d1 = MultimodalSkinNet("resnet50", meta_dim=meta_dim, num_classes=8, use_metadata=True)
    m_d1.load_state_dict(torch.load(MODELS_DIR / "best_D1_multimodal_fusion.pt", map_location="cpu"))
    m_d1.eval()

    return cfg, meta_pre, {"A1": m_a1, "B1": m_b1, "D1": m_d1}


def predict_single(rgb: np.ndarray, age: float | None, sex: str, site: str, policy_key: str, use_tta: bool = True):
    cfg, meta_pre, nets = load_locked_system()
    row = pd.DataFrame([{
        "age_approx": np.nan if age is None else float(age),
        "age_missing": 1 if age is None else 0,
        "sex": np.nan if sex == "Không rõ" else sex,
        "anatom_site_general": np.nan if site == "Không rõ" else site,
    }])
    x_meta = torch.from_numpy(meta_pre.transform(row).astype(np.float32))
    x_img = VAL_TF(rgb).unsqueeze(0)

    def _run_net(net, xm):
        with torch.no_grad():
            if not use_tta:
                return net(x_img, xm).numpy()
            l0 = net(x_img, xm)
            l1 = net(torch.flip(x_img, dims=[3]), xm)
            l2 = net(torch.flip(x_img, dims=[2]), xm)
            l3 = net(torch.flip(x_img, dims=[2, 3]), xm)
            return (0.25 * (l0 + l1 + l2 + l3)).numpy()

    w = cfg["ensemble_weights"]
    logits = (
        w["A1"] * _run_net(nets["A1"], x_meta)
        + w["B1"] * _run_net(nets["B1"], x_meta)
        + w["D1"] * _run_net(nets["D1"], x_meta)
    )
    T = float(cfg["temperature"])
    probs = softmax_np(logits, temperature=T)[0]
    p_mal = float(probs[MALIGNANT_INDICES].sum())
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    max_p = float(np.max(probs))
    top_idx = int(np.argmax(probs))

    # Grad-CAM on D1 (Multimodal ResNet-50 layer4)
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
    }


# Sidebar Navigation
st.sidebar.title("ML13 — Skin Lesion Triage")
st.sidebar.caption("Nghiên cứu học thuật — KHÔNG thay thế bác sĩ chuyên khoa")
page = st.sidebar.radio(
    "Chọn trang:",
    ["1. Phân tích & Khuyến nghị chuyển khám", "2. Giải thích Grad-CAM", "3. Hiệu năng Test & Calibration", "4. Model Card & Giới hạn"],
)

try:
    cfg, _, _ = load_locked_system()
except Exception as exc:
    st.error(f"Chưa tìm thấy đầy đủ tệp mô hình khóa trong models/: {exc}")
    st.stop()

if page == "1. Phân tích & Khuyến nghị chuyển khám":
    st.title("Phân loại Tổn thương da & Sàng lọc Chuyển khám (E2 Calibrated)")
    st.warning("Cảnh báo y khoa: Hệ thống chỉ dành cho ảnh **soi da (dermoscopy)** trong phạm vi nghiên cứu, không áp dụng cho ảnh chụp điện thoại thông thường và không thay thế chẩn đoán mô bệnh học.")

    col1, col2 = st.columns([1.0, 1.2])
    with col1:
        up = st.file_uploader("Tải lên ảnh soi da (JPG/PNG)", type=["jpg", "jpeg", "png"])
        age_unknown = st.checkbox("Không rõ tuổi bệnh nhân", value=False)
        age = None if age_unknown else st.slider("Tuổi bệnh nhân (bước 5 năm)", 0, 85, 55, step=5)
        sex = st.selectbox("Giới tính", ["male", "female", "Không rõ"])
        site = st.selectbox(
            "Vị trí giải phẫu",
            ["anterior torso", "posterior torso", "lower extremity", "upper extremity", "head/neck", "palms/soles", "oral/genital", "lateral torso", "Không rõ"],
        )
        policy_key = st.selectbox(
            "Chính sách ngưỡng chuyển khám (đã khóa trên Val)",
            list(cfg["policies"].keys()),
            format_func=lambda k: f"{k}: {cfg['policies'][k]['label']} (t* = {cfg['policies'][k]['threshold']:.4f})",
        )
        use_tta = st.checkbox("Bật TTA 4 hướng (chính xác hơn)", value=True)

    with col2:
        if up is not None:
            pil_img = Image.open(up).convert("RGB")
            rgb = np.array(pil_img)
            st.image(rgb, caption="Ảnh soi da đầu vào", width=320)
            with st.spinner("Đang chạy Ensemble E2 (EffNet-B0 + ResNet-50 + Multimodal ResNet-50) + Grad-CAM..."):
                out = predict_single(rgb, age, sex, site, policy_key, use_tta=use_tta)
            st.session_state["last_rgb"] = rgb
            st.session_state["last_out"] = out

            if out["refer"]:
                st.error(f"KHUYẾN NGHỊ: CHUYỂN KHÁM CHUYÊN KHOA DA LIỄU — Xác suất nhóm ác tính/tiền ung thư = {out['p_mal']*100:.2f}% (ngưỡng t* = {out['threshold']*100:.2f}%)")
            else:
                st.success(f"KHUYẾN NGHỊ: THEO DÕI ĐỊNH KỲ — Xác suất nhóm ác tính/tiền ung thư = {out['p_mal']*100:.2f}% (< ngưỡng t* = {out['threshold']*100:.2f}%)")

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
    st.title("Giải thích vùng chú ý mô hình (Grad-CAM trên Multimodal ResNet-50)")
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
        c2.image(overlay, caption=f"Grad-CAM Overlay (lớp dự đoán: {CLASS_NAMES[st.session_state['last_out']['top_idx']]})")

    err_fig = FIG_DIR / "f10_gradcam_error_analysis.png"
    if err_fig.exists():
        st.subheader("Phân tích định lượng Grad-CAM & AttentionInsideMask trên tập Test")
        st.image(str(err_fig))

elif page == "3. Hiệu năng Test & Calibration":
    st.title("Hiệu năng Chính thức trên tập Test (n = 2,575) & Calibration")
    for title, fname in [
        ("Bootstrap 95% CI theo lesion_id (2,000 lần) trên Test", "t04_test_bootstrap_ci.csv"),
        ("So sánh 4 Chính sách Ngưỡng Chuyển khám trên Test", "t04b_test_policies.csv"),
        ("Đánh giá Domain Shift theo Nguồn ảnh trên Test", "t04c_test_domain_shift.csv"),
    ]:
        p = TAB_DIR / fname
        if p.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(p), use_container_width=True)
    for fig_name in ["f08_calibration_reliability.png", "f09_test_cm_and_bootstrap.png"]:
        fp = FIG_DIR / fig_name
        if fp.exists():
            st.image(str(fp))

elif page == "4. Model Card & Giới hạn":
    st.title("Model Card & Giới hạn sử dụng lâm sàng")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("Chưa tìm thấy reports/MODEL_CARD.md.")
