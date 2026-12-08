"""Vietnamese corn leaf analysis demo; real model inference remains unconnected."""
from html import escape
import logging

import numpy as np
import streamlit as st

from images import decode_upload, validate_mask
from inference import AnalysisInput, CLASS_NAMES, DISPLAY_NAMES, InferenceNotConnectedError, analyze, make_sample
from result_views import lesion_overlay, pixel_statistics, validate_probabilities

st.set_page_config(page_title="Lá ngô · Phân tích ảnh", page_icon="🌽", layout="wide")

for key, default in {"source": None, "result": None, "status": "empty", "issue": "", "upload_epoch": 0}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def reset_result():
    st.session_state.result = None
    st.session_state.issue = ""


def choose_upload(widget_key):
    reset_result()
    st.session_state.source = None
    uploaded = st.session_state.get(widget_key)
    if uploaded is None:
        st.session_state.status = "empty"
        return
    try:
        st.session_state.source = AnalysisInput(decode_upload(uploaded.getvalue(), uploaded.name), uploaded.name)
        st.session_state.status = "ready"
    except ValueError as exc:
        st.session_state.issue = str(exc)
        st.session_state.status = "error"


def load_preview_sample():
    reset_result()
    source = make_sample("Common_Rust")
    source.name = "la-ngo-mau.png"
    st.session_state.source = source
    st.session_state.upload_epoch += 1
    st.session_state.status = "loading"


def render_sample_button(busy=False):
    st.button("Nạp ảnh mẫu", key="sample_preview", type="tertiary",
              on_click=load_preview_sample, disabled=busy, width="stretch")


def remove_image():
    reset_result()
    st.session_state.source = None
    st.session_state.upload_epoch += 1
    st.session_state.status = "empty"


def start_analysis():
    reset_result()
    st.session_state.status = "loading"


def render_result(source, result):
    # Validate the complete result before displaying any prediction.
    if result.disease_label not in CLASS_NAMES or not np.isfinite(result.confidence) or not 0 <= result.confidence <= 1:
        raise ValueError("Kết quả phân loại không hợp lệ.")
    validate_probabilities(result.probabilities, result.disease_label, result.confidence)
    mask = None if result.segmentation_mask is None else validate_mask(result.segmentation_mask, source.image)
    stats = None if mask is None else pixel_statistics(mask, source.image)
    ratio = None if stats is None else stats["diseased_area_ratio"]

    label_col, area_col = st.columns(2, gap="medium")
    with label_col, st.container(border=False, key="label_result"):
        st.html('<h2 class="result-section-title">Tình trạng lá</h2>')
        st.metric("Tình trạng lá", DISPLAY_NAMES[result.disease_label], label_visibility="collapsed")
    with area_col, st.container(border=False, key="area_result"):
        st.html('<h2 class="result-section-title">Diện tích vùng bệnh</h2>')
        st.metric("Diện tích vùng bệnh", "Chưa xác định" if ratio is None else f"{ratio * 100:.1f}".replace(".", ",") + "%", label_visibility="collapsed")
        st.caption("Trên phần lá được phân đoạn, không tính nền." if ratio is not None else
                   "Chưa có mặt nạ phân đoạn." if mask is None else "Chưa xác định được phần lá trong mặt nạ.")
    st.html('<h2 class="result-section-title">Đối chiếu trên ảnh</h2>')
    original, highlighted = st.columns(2, gap="medium")
    with original, st.container(border=False, key="original_view"):
        st.html('<div class="viewer-title"><b>Ảnh gốc</b></div>')
        st.image(source.image, width="stretch")
    with highlighted, st.container(border=False, key="highlight_view"):
        st.html('<div class="viewer-title"><b>Vùng tổn thương được tô nổi bật</b></div>')
        if mask is None:
            st.info("Chưa có kết quả phân đoạn để tô vùng tổn thương.")
        else:
            st.image(lesion_overlay(source.image, mask), width="stretch")
            st.html('<div class="legend"><i></i> Vùng bệnh</div>')
    if mask is not None and ratio is None:
        st.info("Không có phần lá trong kết quả phân đoạn nên chưa thể tính tỷ lệ vùng bệnh.")
    # Synthetic confidence adds no useful information to the demo.
    if not result.simulated:
        with st.expander("Thông tin bổ sung"):
            st.write(f"Độ tin cậy của nhãn dự đoán: {result.confidence:.1%}".replace(".", ","))
            st.caption("Điểm của mô hình phân loại không bảo đảm dự đoán đúng.")


def render_upload(busy=False):
    widget_key = f"upload_{st.session_state.upload_epoch}"
    st.file_uploader("Chọn ảnh lá ngô", type=["jpg", "jpeg", "png"], key=widget_key,
                     on_change=choose_upload, args=(widget_key,), disabled=busy,
                     max_upload_size=10, label_visibility="collapsed")


def render_actions(busy=False):
    action, remove = st.columns([3, 1], gap="small")
    with action:
        st.button("Đang phân tích…" if busy else "Phân tích ảnh", key="analyze", type="primary",
                  disabled=st.session_state.source is None or busy,
                  on_click=start_analysis, width="stretch")
    with remove:
        st.button("Xóa ảnh", key="remove", on_click=remove_image,
                  disabled=st.session_state.source is None or busy, width="stretch")


def entry_workspace():
    with st.container(key="entry_upload"):
        render_upload()
        render_sample_button()
    if st.session_state.status == "error":
        st.error(st.session_state.issue)


def analysis_page():
    source = st.session_state.source
    status = st.session_state.status
    busy = status == "loading"
    if source is None:
        entry_workspace()
        return

    heading = "Kết quả phân tích" if status == "success" else "Ảnh đã chọn"
    st.html(f'<div class="workspace-heading"><h1>{heading}</h1><span class="file-name">{escape(source.name)}</span></div>')
    change, sample = st.columns([3, 1], gap="medium")
    with change, st.expander("Đổi ảnh"):
        render_upload(busy)
    with sample:
        render_sample_button(busy)

    if status == "success":
        try:
            render_result(source, st.session_state.result)
        except ValueError as exc:
            reset_result()
            st.session_state.issue = str(exc)
            st.session_state.status = "error"
            st.rerun()
        st.button("Xóa ảnh", key="remove", on_click=remove_image, type="tertiary")
        return

    if status == "error":
        st.error(st.session_state.issue)
    elif status == "not_connected":
        st.info("Ảnh đã được tải lên. Mô hình chưa được kết nối nên chưa có dự đoán thật.")

    with st.container(border=False, key="preview_workspace"):
        st.image(source.image, width="stretch")
        render_actions(busy)

    if busy:
        with st.spinner("Đang chuẩn bị kết quả…"):
            try:
                st.session_state.result = analyze(source)
                st.session_state.status = "success"
            except InferenceNotConnectedError:
                st.session_state.status = "not_connected"
            except Exception:
                logging.exception("Analysis failed")
                st.session_state.issue = "Phân tích thất bại. Hãy thử lại hoặc chọn ảnh khác."
                st.session_state.status = "error"
        st.rerun()


analysis_page()
