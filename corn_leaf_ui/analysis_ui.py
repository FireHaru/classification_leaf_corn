"""Vietnamese interface for corn leaf image analysis."""
from html import escape
import logging

import numpy as np
import streamlit as st

from images import decode_upload, validate_mask
from inference import AnalysisInput, CLASS_NAMES, DISPLAY_NAMES, NoLeafDetectedError, analyze
from result_views import lesion_overlay, pixel_statistics, validate_probabilities

ICONS = {
    "image": '''
        <rect x="3" y="3" width="18" height="18" rx="3"/>
        <circle cx="9" cy="9" r="2"/>
        <path d="m3 17 5-5 4 4 4-5 5 6"/>
    ''',
    "chart": '''
        <rect x="3" y="3" width="18" height="18" rx="2"/>
        <path d="M8 17v-4M12 17V7M16 17v-6"/>
    ''',
    "tag": '''
        <path d="M3 3h8l10 10-8 8L3 11Z"/>
        <circle cx="8" cy="8" r="1"/>
    ''',
    "pie": '''
        <path d="M11 3a9 9 0 1 0 10 10H11Z"/>
        <path d="M14 3v7h7a8 8 0 0 0-7-7Z"/>
    ''',
    "layers": '''
        <path d="m12 3 10 6-10 6L2 9Z"/>
        <path d="m2 13 10 6 10-6"/>
        <path d="m2 17 10 6 10-6"/>
    '''
}


def section_heading(text, icon_name, large=False):
    size = "panel-title" if large else "result-section-title"

    st.html(f'''
        <h2 class="{size}">
            <svg viewBox="0 0 24 24"
                 fill="none"
                 stroke="currentColor"
                 stroke-width="1.8"
                 stroke-linecap="round"
                 stroke-linejoin="round"
                 aria-hidden="true">
                {ICONS[icon_name]}
            </svg>
            <span>{escape(text)}</span>
        </h2>
    ''')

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


def remove_image():
    reset_result()
    st.session_state.source = None
    st.session_state.upload_epoch += 1
    st.session_state.status = "empty"


def start_analysis():
    reset_result()
    st.session_state.status = "loading"



def render_result(source, result):
    # Validate model output before displaying it.
    if (
        result.disease_label not in CLASS_NAMES
        or not np.isfinite(result.confidence)
        or not 0 <= result.confidence <= 1
    ):
        raise ValueError("Kết quả phân loại không hợp lệ.")

    validate_probabilities(
        result.probabilities,
        result.disease_label,
        result.confidence,
    )

    mask = (
        None
        if result.segmentation_mask is None
        else validate_mask(
            result.segmentation_mask,
            source.image,
        )
    )

    stats = (
        None
        if mask is None
        else pixel_statistics(mask, source.image)
    )

    ratio = (
        None
        if stats is None
        else stats["diseased_area_ratio"]
    )

    # Classification and disease area.
    label_col, area_col = st.columns(2, gap="small")

    with label_col:
        with st.container(border=False, key="label_result"):
            section_heading("Tình trạng lá", "tag")

            st.metric(
                "Tình trạng lá",
                DISPLAY_NAMES[result.disease_label],
                label_visibility="collapsed",
            )

            english_label = result.disease_label.replace("_", " ")

            st.html(
                f'<p class="metric-note">'
                f'({escape(english_label)})</p>'
            )

    with area_col:
        with st.container(border=False, key="area_result"):
            section_heading("Tỷ lệ vùng bệnh", "pie")

            area_value = (
                "Chưa xác định"
                if ratio is None
                else f"{ratio * 100:.1f}".replace(".", ",") + "%"
            )

            st.metric(
                "Diện tích vùng bệnh",
                area_value,
                label_visibility="collapsed",
            )

            area_note = (
                "Diện tích vùng bệnh trên toàn lá"
                if ratio is not None
                else "Chưa có mặt nạ phân đoạn."
                if mask is None
                else "Chưa xác định được phần lá."
            )

            st.html(
                f'<p class="metric-note">{area_note}</p>'
            )

    # Segmentation overlay.
    with st.container(border=False, key="highlight_view"):
        section_heading(
            "Vùng tổn thương (phân đoạn)",
            "layers",
        )

        if mask is None:
            st.info(
                "Chưa có kết quả phân đoạn "
                "để tô vùng tổn thương."
            )
        else:
            st.image(
                lesion_overlay(source.image, mask),
                width="stretch",
            )

            st.html(
                '<div class="legend">'
                '<i></i> Vùng bệnh'
                '</div>'
            )

    if mask is not None and ratio is None:
        st.info(
            "Không có phần lá trong kết quả phân đoạn "
            "nên chưa thể tính tỷ lệ vùng bệnh."
        )

    # Additional information.
    with st.expander(
        "Thông tin bổ sung",
        expanded=False,
        icon=":material/info:",
    ):
        score = f"{result.confidence:.3f}".replace(".", ",")

        st.html(
            f'<div class="prediction-score">'
            f'Điểm dự đoán của mô hình: '
            f'<strong>{score}</strong>'
            f'</div>'
        )

        st.caption(
            "Lưu ý: Điểm dự đoán là giá trị do mô hình "
            "tính toán, không phải xác suất kết quả đúng."
        )


def render_upload(busy=False):
    widget_key = f"upload_{st.session_state.upload_epoch}"
    st.file_uploader("Chọn ảnh lá ngô", type=["jpg", "jpeg", "png"], key=widget_key,
                     on_change=choose_upload, args=(widget_key,), disabled=busy,
                     max_upload_size=10, label_visibility="collapsed")


def render_actions(busy=False):
    with st.container(key="image_actions"):

        upload_col, remove_col = st.columns(
            [3, 2],
            gap="small",
        )

        with upload_col:
            with st.container(key="change_image"):
                render_upload(busy)

        with remove_col:
            st.button(
                "Xóa ảnh",
                key="remove",
                icon=":material/delete:",
                on_click=remove_image,
                disabled=busy,
                width="stretch",
            )

        st.button(
            "Đang phân tích…" if busy else "Phân tích ảnh",
            key="analyze",
            type="primary",
            icon=":material/play_arrow:",
            disabled=busy,
            on_click=start_analysis,
            width="stretch",
        )


def entry_workspace():
    with st.container(key="entry_upload"):
        render_upload()
    if st.session_state.status == "error":
        st.error(st.session_state.issue)



def analysis_page():
    source = st.session_state.source
    status = st.session_state.status
    busy = status == "loading"

    if source is None:
        entry_workspace()
        return

    with st.container(
        border=False,
        key="analysis_workspace",
    ):
        left, right = st.columns(
            [0.46, 0.54],
            gap="medium",
            vertical_alignment="top",
        )

        # LEFT: Original image and controls.
        with left:
            with st.container(
                border=False,
                key="input_panel",
            ):
                section_heading(
                    "Ảnh đầu vào",
                    "image",
                    large=True,
                )

                with st.container(
                    border=False,
                    key="original_view",
                ):
                    st.image(
                        source.image,
                        width="stretch",
                    )

                render_actions(busy)

        # RIGHT: Prediction results.
        with right:
            with st.container(
                border=False,
                key="result_panel",
            ):
                section_heading(
                    "Kết quả phân tích",
                    "chart",
                    large=True,
                )

                if status == "success":
                    try:
                        render_result(
                            source,
                            st.session_state.result,
                        )

                    except ValueError as exc:
                        reset_result()
                        st.session_state.issue = str(exc)
                        st.session_state.status = "error"
                        st.rerun()

                elif status == "error":
                    st.error(st.session_state.issue)

                elif busy:
                    with st.spinner(
                        "Đang chuẩn bị kết quả…"
                    ):
                        try:
                            st.session_state.result = analyze(
                                source
                            )
                            st.session_state.status = "success"

                        except NoLeafDetectedError as exc:
                            st.session_state.issue = str(exc)
                            st.session_state.status = "error"

                        except Exception:
                            logging.exception("Analysis failed")

                            st.session_state.issue = (
                                "Phân tích thất bại. "
                                "Hãy thử lại hoặc chọn ảnh khác."
                            )

                            st.session_state.status = "error"

                    st.rerun()

                else:
                    st.info(
                        "Bấm Phân tích ảnh để xem kết quả."
                    )


analysis_page()
