"""Run from any directory: python -m streamlit run path/to/corn_leaf_ui/app.py."""
from pathlib import Path
import logging
import time

import numpy as np
import streamlit as st

from images import decode_upload, diseased_ratio, make_overlay, validate_mask
from inference import (
    AnalysisInput, CLASS_NAMES, DISPLAY_NAMES, InferenceNotConnectedError, analyze, make_sample,
)


st.set_page_config(page_title="Corn Leaf Lens · Demo", page_icon="🌱", layout="wide")
st.markdown(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

for key, default in {"source": None, "result": None, "status": "empty", "issue": "", "upload_epoch": 0}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def reset_result():
    st.session_state.result = None
    st.session_state.issue = ""


def choose_upload(widget_key):
    # Always clear both input and result before trying to read a new file.
    reset_result()
    st.session_state.source = None
    uploaded = st.session_state.get(widget_key)
    if uploaded is None:
        st.session_state.status = "empty"
        return
    try:
        image = decode_upload(uploaded.getvalue(), uploaded.name)
        st.session_state.source = AnalysisInput(image, uploaded.name)
        st.session_state.status = "ready"
    except ValueError as exc:
        st.session_state.issue = str(exc)
        st.session_state.status = "error"


def load_sample():
    reset_result()
    st.session_state.source = make_sample(st.session_state.sample_choice)
    st.session_state.upload_epoch += 1
    st.session_state.status = "ready"


def remove_image():
    reset_result()
    st.session_state.source = None
    st.session_state.upload_epoch += 1
    st.session_state.status = "empty"


def start_analysis():
    reset_result()
    st.session_state.status = "loading"


def render_result(source, result):
    if result.disease_label not in CLASS_NAMES or not np.isfinite(result.confidence) or not 0 <= result.confidence <= 1:
        raise ValueError("Kết quả phân loại không hợp lệ.")
    mask = None if result.segmentation_mask is None else validate_mask(result.segmentation_mask, source.image)
    if result.simulated:
        st.warning("DEMO MÔ PHỎNG — KHÔNG PHẢI KẾT QUẢ MÔ HÌNH THẬT", icon="🧪")
    st.markdown('<p class="eyebrow">PHÂN LOẠI</p>', unsafe_allow_html=True)
    label, confidence = st.columns([1.5, 1])
    label.metric("Lớp dự đoán", DISPLAY_NAMES[result.disease_label])
    confidence.metric("Độ tin cậy", f"{result.confidence:.1%}")
    st.caption("Confidence là độ tự tin của nhãn dự đoán, không xác nhận tác nhân gây bệnh.")
    st.divider()
    st.markdown('<p class="eyebrow">PHÂN ĐOẠN</p>', unsafe_allow_html=True)
    original, overlay = st.columns(2)
    original.image(source.image, caption="Ảnh gốc", width="stretch")
    if mask is None:
        overlay.info("Chưa có kết quả phân đoạn.")
    else:
        overlay.image(make_overlay(source.image, mask), caption="Overlay · lớp phủ phân đoạn", width="stretch")
        st.markdown('<div class="legend"><span><i class="bg"></i>Nền · không tô màu</span><span><i class="healthy"></i>Lá khỏe</span><span><i class="disease"></i>Vùng bệnh</span></div>', unsafe_allow_html=True)
        st.divider()
        ratio = diseased_ratio(mask)
        st.markdown('<p class="eyebrow">TỶ LỆ VÙNG BỆNH TRÊN LÁ</p>', unsafe_allow_html=True)
        if ratio is None:
            st.warning("Không tìm thấy pixel lá trong mask; không thể tính tỷ lệ vùng bệnh.")
        else:
            st.metric("Tỷ lệ pixel vùng bệnh", f"{ratio:.1%}")
            diseased = int(np.count_nonzero(mask == 2))
            healthy = int(np.count_nonzero(mask == 1))
            st.caption(f"{diseased:,} ÷ ({healthy:,} + {diseased:,}) × 100% · loại trừ pixel nền")
            st.progress(ratio)
        st.caption("Tỷ lệ pixel trong ảnh không đồng nghĩa với mức độ nghiêm trọng sinh học.")
    st.caption(f"Tác nhân gây bệnh: {result.pathogen}. Chỉ tra cứu khi có bảng ánh xạ đã kiểm chứng.")


st.markdown('<p class="brand">🌱 &nbsp; HỌC SÂU · DEMO DỰ ÁN MÔN HỌC</p>', unsafe_allow_html=True)
st.title("Phân loại và phân đoạn bệnh trên lá ngô")
st.markdown('<p class="intro">Một ảnh đầu vào, hai thành phần: phân loại bệnh và phân đoạn vùng lá. Xem nhãn dự đoán, lớp phủ phân đoạn và tỷ lệ vùng bệnh trên phần lá.</p>', unsafe_allow_html=True)
st.caption("4 lớp: Healthy · Common Rust · Gray Leaf Spot · Blight")
st.divider()

busy = st.session_state.status == "loading"
left, right = st.columns([.42, .58], gap="large")
with left:
    with st.container(border=True, key="input_card"):
        st.markdown('<p class="eyebrow">BƯỚC 1 · JPG / JPEG / PNG</p>', unsafe_allow_html=True)
        st.subheader("Ảnh đầu vào")
        widget_key = f"upload_{st.session_state.upload_epoch}"
        st.file_uploader("Chọn hoặc kéo thả ảnh lá ngô", type=["jpg", "jpeg", "png"],
                         key=widget_key, on_change=choose_upload, args=(widget_key,), disabled=busy,
                         max_upload_size=10, help="Giới hạn tạm thời: 10 MB, 16 triệu pixel. Nhóm có thể điều chỉnh khi tích hợp.")
        source = st.session_state.source
        if source is not None:
            st.image(source.image, width="stretch")
            st.caption(f"{source.name} · {source.image.width} × {source.image.height} px")
            if source.sample_class:
                st.caption("ẢNH MINH HỌA TỔNG HỢP · không phải ảnh dataset hoặc nhãn chuyên gia")
            st.button("Xóa ảnh", key="remove", on_click=remove_image, disabled=busy, width="stretch")
        st.button("Đang phân tích…" if busy else "Phân tích", key="analyze", type="primary",
                  disabled=source is None or busy, on_click=start_analysis, width="stretch")
        st.divider()
        st.markdown("**Xem trước bằng ảnh mẫu**")
        st.caption("Mô hình thật chưa được kết nối. Ảnh minh họa và số liệu cố định dưới đây chỉ dùng để kiểm tra giao diện.")
        st.selectbox("Chọn lớp cho ví dụ mô phỏng", CLASS_NAMES, index=1,
                     format_func=lambda value: DISPLAY_NAMES[value], key="sample_choice", disabled=busy)
        st.button("Nạp ảnh mẫu", key="sample", on_click=load_sample, disabled=busy, width="stretch")

with right:
    with st.container(border=True, key="results_card"):
        st.markdown('<p class="eyebrow">BƯỚC 2</p>', unsafe_allow_html=True)
        st.subheader("Kết quả")
        status = st.session_state.status
        if status in {"empty", "ready"}:
            heading = "Sẵn sàng phân tích" if status == "ready" else "Chưa có kết quả"
            hint = "Nhấn Phân tích để tiếp tục với ảnh đang hiển thị." if status == "ready" else "Tải ảnh của cậu hoặc nạp ảnh mẫu để bắt đầu."
            st.markdown(f'<div class="empty-stage"><span class="leaf-symbol">♧</span><h3>{heading}</h3><p>{hint}</p></div>', unsafe_allow_html=True)
        elif status == "loading":
            with st.spinner("Đang phân tích ảnh…", show_time=True):
                try:
                    # Briefly expose loading in this UI-only demo, not a model runtime.
                    time.sleep(.6)
                    st.session_state.result = analyze(st.session_state.source)
                    st.session_state.status = "success"
                except InferenceNotConnectedError:
                    st.session_state.status = "not_connected"
                except Exception:
                    logging.exception("Analysis failed")
                    st.session_state.issue = "Phân tích thất bại. Cậu có thể nhấn Phân tích để thử lại hoặc chọn ảnh khác."
                    st.session_state.status = "error"
            st.rerun()
        elif status == "not_connected":
            st.info("Ảnh đã được tải lên và hiển thị. Pipeline mô hình chưa được kết nối nên chưa có dự đoán cho ảnh này.", icon="ℹ️")
            st.caption("Để kiểm tra bố cục kết quả, chọn lớp và nhấn Nạp ảnh mẫu, rồi Phân tích.")
        elif status == "error":
            st.error(st.session_state.issue, icon="⚠️")
        elif status == "success":
            try:
                render_result(st.session_state.source, st.session_state.result)
            except ValueError as exc:
                st.session_state.result = None
                st.session_state.issue = str(exc)
                st.session_state.status = "error"
                st.rerun()

st.divider()
st.markdown('<p class="footer">Chỉ dùng để minh họa học thuật. Không phải công cụ chẩn đoán.<br>Chưa có cơ chế xác định ảnh ngoài miền dữ liệu; không dùng demo để kết luận về ảnh bất kỳ.</p>', unsafe_allow_html=True)
