"""ML13 · Official D5 (DenseNet-121 Multi-Scale Multi-Task 3-Seed Ensemble) Demo.
Run: streamlit run app/app.py
"""
from __future__ import annotations

import json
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
from src.densenet_multitask import gradcam, load_d5_ensemble, softmax_np

MODELS_DIR = ROOT / "models"
TAB_DIR = ROOT / "reports" / "tables"
FIG_DIR = ROOT / "reports" / "figures"
CONFIG_PATH = MODELS_DIR / "locked_deployment_config.json"
MODEL_CARD_PATH = ROOT / "reports" / "MODEL_CARD.md"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _np_to_tensor(arr: np.ndarray) -> torch.Tensor:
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
    rgb_224 = rgb if rgb.shape[:2] == (224, 224) else cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = np.asarray(rgb_224, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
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

st.set_page_config(page_title="ML13 — D5 Skin Lesion Triage Demo", layout="wide")


@st.cache_resource
def load_d5_system():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    meta_enc = PortableMetadataEncoder.from_json(MODELS_DIR / "meta_preprocessor_params.json")
    ckpt_paths = [ROOT / p for p in cfg["checkpoints"]]
    missing = [str(p) for p in ckpt_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu checkpoint D5: {missing}")
    nets = load_d5_ensemble(ckpt_paths, device="cpu")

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


def predict_d5(rgb: np.ndarray, age: float | None, sex: str, site: str, mode_key: str, policy_key: str):
    cfg, meta_enc, nets, ood_bundle = load_d5_system()
    mode_cfg = cfg["modes"][mode_key]
    x_meta = _np_to_tensor(meta_enc.transform_single(age, sex, site)).unsqueeze(0)
    rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    x_img = preprocess_rgb_to_tensor(rgb_224)

    ood_sim, ood_status = compute_ood_score(x_img, ood_bundle)

    views = [x_img, x_img.flip(3), x_img.flip(2), x_img.flip(2, 3)] if mode_cfg["use_tta4"] else [x_img]
    seed_logits = []
    with torch.no_grad():
        for net in nets:
            v_out = torch.stack([net(v, x_meta)[0] for v in views]).mean(0)
            seed_logits.append(_tensor_to_np(v_out))
    logits_raw = np.mean(seed_logits, axis=0)  # (1, 8)

    # Phan loai 8 lop: ap dung Logit Adjustment tau = 0.20
    tau = float(cfg["logit_adjustment_tau"])
    log_prior = np.asarray(cfg["log_prior"], dtype=np.float64)[None, :]
    top_idx = int(np.argmax(logits_raw - tau * log_prior, axis=1)[0])

    # Xac suat hieu chuan & diem chuyen kham tu logits goc (truoc Logit Adjustment)
    T_star = float(mode_cfg["T_star"])
    probs_cal = softmax_np(logits_raw, temperature=T_star)[0]
    p_mal = float(probs_cal[MALIGNANT_INDICES].sum())
    entropy = float(-np.sum(probs_cal * np.log(np.clip(probs_cal, 1e-12, 1.0))))
    max_p = float(np.max(probs_cal))

    # Grad-CAM tren nhanh DenseNet-121 Multi-Scale (seed 75 dai dien)
    cam_224 = gradcam(nets[0], x_img, x_meta, top_idx)

    th = float(mode_cfg["policies"][policy_key]["threshold"])
    refer = p_mal >= th
    uncertain = (max_p < 0.40) or (entropy > 1.55)
    return {
        "probs": probs_cal,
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
        "mode_label": mode_cfg["label"],
    }


# Sidebar
st.sidebar.title("ML13 — Mô hình D5 (DenseNet-121)")
st.sidebar.caption("Nghiên cứu học thuật — KHÔNG thay thế bác sĩ chuyên khoa")
st.sidebar.markdown("**Kiến trúc:** DenseNet-121 Multi-Scale Multi-Task (3 seed: 75, 42, 123 · 22,19M tham số)")
st.sidebar.caption("Điểm chuyển khám = P(MEL) + P(BCC) + P(SCC) + P(AK)")

try:
    cfg, _, _, _ = load_d5_system()
except Exception as exc:
    st.error(f"Chưa tìm thấy đầy đủ tệp mô hình khóa D5 trong models/: {exc}")
    st.stop()

mode_options = {
    "fast_single": "Fast Mode (D5 Single · 3 forward · Khuyên dùng Demo)",
    "accurate_tta4": "Accurate Mode (D5 TTA-4 · 12 forward · Bản khóa báo cáo)",
}
mode_key = st.sidebar.selectbox("Chế độ suy luận", list(mode_options.keys()), format_func=lambda k: mode_options[k], index=0)

page = st.sidebar.radio(
    "Chọn trang:",
    [
        "1. Phân tích & Khuyến nghị chuyển khám",
        "2. Giải thích Grad-CAM",
        "3. Tiến trình D1–D5 & Hiệu năng Test",
        "4. Model Card & Giới hạn",
    ],
)

if page == "1. Phân tích & Khuyến nghị chuyển khám":
    st.title("D5 · Phân loại 8 lớp tổn thương da & Sàng lọc chuyển khám")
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
        policies = cfg["modes"][mode_key]["policies"]
        policy_key = st.selectbox("Chính sách ngưỡng chuyển khám (đã khóa trên Val)", list(policies.keys()), index=0)
        pol = policies[policy_key]
        st.caption(f"{pol['label']} · t* = {pol['threshold']:.5f}")
        st.caption(f"T* = {cfg['modes'][mode_key]['T_star']:.4f} · Logit Adjustment tau = {cfg['logit_adjustment_tau']:.2f}")

    with col2:
        if up is not None:
            file_bytes = np.frombuffer(up.getvalue(), dtype=np.uint8)
            bgr_dec = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr_dec, cv2.COLOR_BGR2RGB) if bgr_dec is not None else np.array(Image.open(up).convert("RGB"))
            st.image(rgb, caption="Ảnh soi da đầu vào", width=320)
            with st.spinner("Đang kiểm tra OOD, chạy D5 và tính Grad-CAM..."):
                out = predict_d5(rgb, age, sex, site, mode_key, policy_key)
            st.session_state["last_rgb"] = rgb
            st.session_state["last_out"] = out

            if out["ood_status"] in {"unknown", "ood_borderline"}:
                st.warning("Chưa chắc chắn. Không xác nhận được ảnh thuộc miền soi da chuẩn — cần bác sĩ kiểm tra trực tiếp.")
            elif out["ood_status"] == "ood_reject":
                st.error(
                    f"NGOÀI MIỀN DỮ LIỆU (OOD): Độ tương đồng Cosine = {out['ood_sim']:.3f} "
                    f"< ngưỡng p1% ảnh soi da ({out['ood_p01']:.3f}). Ảnh có thể không phải ảnh soi da chuẩn."
                )
            elif out["refer"]:
                st.error(f"KHUYẾN NGHỊ CHUYỂN KHÁM — Xác suất nhóm nguy cơ = {out['p_mal']*100:.2f}% (>= ngưỡng t* = {out['threshold']*100:.2f}%)")
            else:
                st.success(f"DƯỚI NGƯỠNG CHUYỂN KHÁM (không loại trừ bệnh) — Xác suất nhóm nguy cơ = {out['p_mal']*100:.2f}% (< ngưỡng t* = {out['threshold']*100:.2f}%)")

            if out["uncertain"]:
                st.warning(f"Độ bất định cao (Max Prob = {out['max_p']*100:.1f}%, Entropy = {out['entropy']:.2f}): Cần bác sĩ chuyên khoa kiểm tra trực tiếp.")

            st.info(
                f"Nhãn phân loại chính (sau Logit Adjustment tau = 0,20): **{CLASS_NAMES[out['top_idx']]}** — {CLASS_VN[CLASS_NAMES[out['top_idx']]]}"
            )
            st.caption(
                "Lưu ý: Nhãn phân loại chính áp dụng Logit Adjustment (tau = 0,20) để tăng độ nhạy cho các lớp hiếm; "
                "bảng Top-3 và điểm chuyển khám dùng xác suất hiệu chuẩn Temperature Scaling trước Logit Adjustment, "
                "nên ở các ca biên nhãn chính có thể khác Top-1 xác suất."
            )
            order = np.argsort(out["probs"])[::-1]
            top3 = pd.DataFrame([
                {"Lớp": CLASS_NAMES[i], "Diễn giải": CLASS_VN[CLASS_NAMES[i]], "Xác suất hiệu chuẩn (%)": round(float(out["probs"][i]) * 100, 2)}
                for i in order[:3]
            ])
            st.subheader("Top 3 lớp theo xác suất đã hiệu chuẩn (Temperature Scaling)")
            st.table(top3)
        else:
            st.info("Hãy tải lên 1 ảnh soi da ở cột bên trái để xem dự đoán và bản đồ nhiệt Grad-CAM.")

elif page == "2. Giải thích Grad-CAM":
    st.title("D5 · Giải thích trực quan Grad-CAM (DenseNet-121 Multi-Scale)")
    st.caption("Grad-CAM được tính từ bản đồ đặc trưng sau lớp norm5 (DenseBlock 4) của nhánh DenseNet-121 Multi-Scale.")
    if "last_out" not in st.session_state:
        st.info("Vui lòng tải ảnh ở Trang 1 trước để xem Grad-CAM tương ứng.")
    else:
        rgb = cv2.resize(st.session_state["last_rgb"], (224, 224))
        cam = st.session_state["last_out"]["cam_224"]
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = np.clip(0.58 * rgb + 0.42 * heat, 0, 255).astype(np.uint8)
        c1, c2 = st.columns(2)
        c1.image(rgb, caption="Ảnh soi da 224x224")
        c2.image(overlay, caption=f"Grad-CAM D5 (lớp dự đoán: {CLASS_NAMES[st.session_state['last_out']['top_idx']]})")

elif page == "3. Tiến trình D1–D5 & Hiệu năng Test":
    st.title("Tiến trình D1 → D5 & Đánh giá chính thức trên Test (n = 2.575)")
    tables = [
        ("Phân rã tham số 5 mô hình D1 → D5", "t03_d1_d5_param_breakdown.csv"),
        ("Kết quả Validation 5 mô hình D1 → D5 (n = 2.448)", "t03_d1_d5_validation_summary.csv"),
        ("Kết quả Test D5: Accurate vs Fast vs Stress Test thiếu Metadata", "t04_d5_test_modes_and_stress.csv"),
        ("Đối chiếu tiến trình D1 → D5 trên tập Test (n = 2.575)", "t04_d1_d5_test_comparison.csv"),
        ("Bootstrap 2.000 lần theo lesion_id (95% CI)", "t04_d5_test_bootstrap_ci.csv"),
        ("Chi tiết 8 lớp trên Test (D5 Accurate)", "t04e_d5_test_per_class.csv"),
        ("4 chính sách chuyển khám P1–P4 trên Test", "t04b_d5_test_policies.csv"),
        ("Phân tích Domain Shift theo nguồn ảnh trên Test", "t04c_d5_test_domain_shift.csv"),
    ]
    for title, fname in tables:
        p = TAB_DIR / fname
        if p.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(p).round(4), use_container_width=True)

    for fig_name in [
        "f07_densenet_d5_architecture.png",
        "f07b_d1_d5_progression_val.png",
        "f08_d5_calibration_reliability.png",
        "f09_d5_test_cm_8x8_2x2.png",
    ]:
        fp = FIG_DIR / fig_name
        if fp.exists():
            st.image(str(fp))

elif page == "4. Model Card & Giới hạn":
    st.title("Model Card & Giới hạn sử dụng lâm sàng (D5)")
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("Chưa tìm thấy reports/MODEL_CARD.md.")
