"""Vietnamese interface for corn leaf image analysis."""
from dataclasses import dataclass
from html import escape
from io import BytesIO
import logging
from pathlib import PureWindowsPath
import re
from zipfile import ZipFile

import streamlit as st

from images import decode_upload
from inference import AnalysisInput, DISPLAY_NAMES, NoLeafDetectedError, analyze
from result_views import DISEASE_COLORS, ResultView, prepare_result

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


@dataclass
class BatchImage:
    name: str
    data: bytes
    result: ResultView | None = None
    issue: str = ""
    issue_status: str = ""


for key, default in {"batch": [], "upload_issues": [], "busy": False, "upload_epoch": 0,
                     "download_archives": {}}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def choose_upload(widget_key):
    uploaded = st.session_state[widget_key]
    if not uploaded:
        return

    batch = []
    issues = []
    for file in uploaded:
        data = file.getvalue()
        try:
            decode_upload(data, file.name)
        except ValueError as exc:
            issues.append(f"{file.name} — {exc}")
        else:
            batch.append(BatchImage(file.name, data))
    st.session_state.batch = batch
    st.session_state.upload_issues = issues
    st.session_state.busy = False
    st.session_state.download_archives.clear()
    # Each new selection replaces the displayed batch. Reset the native widget
    # so it does not append already imported files to the next selection.
    st.session_state.upload_epoch += 1


def clear_batch():
    st.session_state.batch = []
    st.session_state.upload_issues = []
    st.session_state.busy = False
    st.session_state.download_archives.clear()
    st.session_state.upload_epoch += 1


def start_analysis():
    for item in st.session_state.batch:
        item.result = None
        item.issue = ""
        item.issue_status = ""
    st.session_state.download_archives.clear()
    st.session_state.busy = True


def analyze_batch(batch):
    progress = st.progress(0.0, text="Đang phân tích ảnh…")
    for index, item in enumerate(batch):
        if item.result is not None or item.issue:
            continue
        progress.progress(index / len(batch), text=f"Đang phân tích ảnh {index + 1}/{len(batch)}…")
        try:
            image = decode_upload(item.data, item.name)
            item.result = prepare_result(image, analyze(AnalysisInput(image, item.name)))
        except NoLeafDetectedError as exc:
            item.issue = str(exc)
            item.issue_status = exc.status
        except ValueError as exc:
            item.issue = str(exc)
        except Exception:
            logging.exception("Analysis failed")
            item.issue = "Phân tích thất bại. Hãy thử lại hoặc chọn ảnh khác."

    st.session_state.busy = False
    st.rerun()


def format_percent(value):
    return f"{value:.1f}%".replace(".", ",")


def render_disease_table(diseases, colored):
    section_heading("Bệnh phát hiện", "chart")
    rows = []
    for disease in diseases:
        name = escape(DISPLAY_NAMES[disease.label])
        if colored:
            name = (
                f'<span class="disease-swatch" style="background-color:rgb{DISEASE_COLORS[disease.label]}" '
                f'aria-hidden="true"></span>{name}'
            )
        rows.append(
            f'<tr><th scope="row">{name}</th>'
            f'<td>{format_percent(disease.score_pct)}</td>'
            f'<td>{format_percent(disease.area_pct)}</td></tr>'
        )

    st.html(f'''
        <table class="disease-table" aria-label="Kết quả từng bệnh">
            <thead><tr><th scope="col">Tên bệnh</th><th scope="col">Điểm dự đoán</th>
                <th scope="col">Diện tích trên lá</th></tr></thead>
            <tbody>{''.join(rows)}</tbody>
        </table>
    ''')


def result_filename(name):
    stem = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", PureWindowsPath(name).stem)
    return f"{stem or 'anh'}-ket-qua.png"


def results_zip(kind, files):
    archives = st.session_state.download_archives
    if not files:
        archives.pop(kind, None)
        return b""

    indices = tuple(files)
    cached = archives.get(kind)
    if cached is not None and cached[0] == indices:
        return cached[1]

    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            for filename, png in files.values():
                archive.writestr(filename, png)
        payload = buffer.getvalue()
    archives[kind] = (indices, payload)
    return payload


def render_downloads(batch, current):
    outputs = {index: item.result.output_png for index, item in enumerate(batch)
               if item.result is not None and item.result.output_png is not None}
    if not outputs:
        return

    epoch = st.session_state.upload_epoch
    with st.container(key="result_downloads"):
        if current in outputs:
            st.download_button(
                "Tải ảnh hiện tại (PNG)", outputs[current],
                file_name=result_filename(batch[current].name), mime="image/png",
                key=f"download_{epoch}_{current}", icon=":material/download:", on_click="ignore", width="stretch",
            )

        if len(batch) == 1:
            return

        digits = max(2, len(str(len(batch))))
        files = {index: (f"{index + 1:0{digits}d}-{result_filename(batch[index].name)}", data)
                 for index, data in outputs.items()}
        with st.expander("Tải nhiều ảnh (ZIP)", icon=":material/folder_zip:"):
            st.caption(f"Có {len(files)} ảnh phân đoạn trong {len(batch)} ảnh đầu vào.")
            all_zip = results_zip("all", files)
            st.download_button(
                "Tải tất cả (ZIP)", all_zip,
                file_name="ket-qua-tat-ca.zip", mime="application/zip",
                key=f"download_all_{epoch}", icon=":material/download:", on_click="ignore", width="stretch",
            )
            selected = st.multiselect(
                "Chọn ảnh kết quả để tải", list(files),
                format_func=lambda index: f"{index + 1}. {batch[index].name}",
                placeholder="Chọn ảnh", key=f"download_selection_{epoch}",
            )
            selected_files = {index: file for index, file in files.items() if index in selected}
            selected_zip = all_zip if len(selected_files) == len(files) else results_zip("selected", selected_files)
            st.download_button(
                "Tải ảnh đã chọn (ZIP)", selected_zip,
                file_name="ket-qua-da-chon.zip", mime="application/zip", disabled=not selected_files,
                key=f"download_selected_{epoch}", icon=":material/download:", on_click="ignore", width="stretch",
            )


def render_result(result):
    disease_count = len(result.diseases)
    leaf_status = DISPLAY_NAMES[result.label]
    if disease_count > 1:
        leaf_status = f"Phát hiện {disease_count} bệnh"

    with st.container(border=False, key="label_result"):
        section_heading("Tình trạng lá", "tag")
        st.metric("Tình trạng lá", leaf_status, label_visibility="collapsed")
        if result.no_detection:
            st.html('<p class="metric-note">Trong nhóm bệnh mô hình hỗ trợ</p>')
        elif disease_count <= 1:
            english_label = result.label.replace("_", " ")
            st.html(f'<p class="metric-note">({escape(english_label)})</p>')

    with st.container(border=False, key="area_result"):
        section_heading("Tỷ lệ vùng bệnh", "pie")
        area_value = "Chưa xác định" if result.area_pct is None else format_percent(result.area_pct)
        st.metric("Diện tích vùng bệnh", area_value, label_visibility="collapsed")
        st.html(f'<p class="metric-note">{result.area_note}</p>')

    if result.no_detection:
        st.info("Mô hình kiểm tra ba bệnh gồm gỉ sắt thường, đốm lá xám và cháy lá. "
                "Các dấu hiệu ngoài nhóm này cần được đánh giá riêng.")
        return

    if result.output_png is not None and not result.has_disease_mask:
        st.html('<div class="legend"><i></i> Vùng bệnh</div>')
    if result.output_png is not None and result.area_pct is None:
        st.info("Không có phần lá trong kết quả phân đoạn nên chưa thể tính tỷ lệ vùng bệnh.")

    if result.diseases:
        render_disease_table(result.diseases, colored=result.has_disease_mask)
        st.caption("Điểm dự đoán do mô hình tính cho từng bệnh. Tỷ lệ diện tích tính trên vùng lá đã xác định.")
    else:
        with st.expander("Thông tin bổ sung", icon=":material/info:"):
            score = f"{result.confidence:.3f}".replace(".", ",")
            st.html(
                f'<div class="prediction-score">'
                f'Điểm dự đoán của mô hình: <strong>{score}</strong></div>'
            )
            st.caption("Điểm dự đoán do mô hình tính cho kết quả này.")


def render_comparison(item):
    original, processed = st.columns(2, gap="small")
    with original, st.container(border=False, key="original_view"):
        section_heading("Ảnh gốc", "image")
        st.image(decode_upload(item.data, item.name), width="stretch", alt="Ảnh gốc")

    with processed, st.container(border=False, key="highlight_view"):
        section_heading("Ảnh phân đoạn", "layers")
        result = item.result
        if result is not None and result.output_png is not None:
            st.image(result.output_png, width="stretch", output_format="PNG", alt="Ảnh đã tô vùng tổn thương")
        else:
            message = "Chờ kết quả phân tích"
            if item.issue_status == "not_corn":
                message = "Ảnh không phải lá ngô · Không tạo ảnh phân đoạn"
            elif item.issue_status:
                message = "Chưa xác định được vùng lá · Không tạo ảnh phân đoạn"
            elif item.issue or result is not None:
                message = "Chưa có ảnh phân đoạn"
            st.html(f'<p class="comparison-placeholder">{message}</p>')


def render_gate_notice(status):
    notices = {
        "not_corn": (
            "Ảnh này không phải lá ngô",
            "Ứng dụng chưa phân tích bệnh vì ảnh được xác định không phải lá ngô.",
            "Chọn ảnh có lá ngô rõ nét, đủ sáng và chiếm phần lớn khung hình.",
        ),
        "unsure": (
            "Chưa thể xác nhận đây là lá ngô",
            "Ảnh chưa đủ rõ để ứng dụng kết luận và phân tích bệnh.",
            "Chụp lại gần hơn, đủ sáng và lấy nét rõ vào lá ngô.",
        ),
        "no_leaf": (
            "Chưa xác định được lá ngô trong ảnh",
            "Ứng dụng chưa tìm thấy vùng lá đủ rõ để bắt đầu phân tích.",
            "Chọn ảnh chụp lá ngô rõ nét, không bị che khuất.",
        ),
    }
    title, description, guidance = notices[status]
    st.html(f'''
        <section class="leaf-gate-notice" role="status" aria-live="polite">
            <div class="leaf-gate-notice-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
                     stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="9"/>
                    <path d="M12 7.5v5M12 16.5h.01"/>
                </svg>
            </div>
            <div>
                <p class="leaf-gate-notice-label">KẾT QUẢ KIỂM TRA ẢNH</p>
                <h2>{escape(title)}</h2>
                <p class="leaf-gate-notice-copy">{escape(description)}</p>
                <p class="leaf-gate-notice-guidance"><strong>Gợi ý:</strong> {escape(guidance)}</p>
            </div>
        </section>
    ''')


def render_upload(busy=False):
    widget_key = f"upload_{st.session_state.upload_epoch}"
    st.file_uploader("Chọn ảnh lá ngô", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key=widget_key,
                     on_change=choose_upload, args=(widget_key,), disabled=busy,
                     max_upload_size=10, label_visibility="collapsed")


def render_actions(count, busy):
    with st.container(key="image_actions"):
        label = "Phân tích ảnh" if count == 1 else f"Phân tích {count} ảnh"
        st.button(
            "Đang phân tích…" if busy else label,
            key="analyze",
            type="primary",
            icon=":material/play_arrow:",
            disabled=busy,
            on_click=start_analysis,
            width="stretch",
        )
        with st.container(key="change_batch"):
            render_upload(busy)
        st.button(
            "Xóa tất cả" if count > 1 else "Xóa ảnh",
            key="remove",
            icon=":material/delete:",
            on_click=clear_batch,
            disabled=busy,
            width="stretch",
        )


def render_upload_issues():
    if st.session_state.upload_issues:
        st.error("Không tải được các tệp sau:")
        for issue in st.session_state.upload_issues:
            st.text(issue)


def step_image(picker_key, direction):
    index = st.session_state[picker_key] + direction
    if 0 <= index < len(st.session_state.batch):
        st.session_state[picker_key] = index


def select_image(batch, busy):
    if len(batch) == 1:
        st.html(f'<p class="input-filename">{escape(batch[0].name)}</p>')
        return 0

    picker_key = f"image_picker_{st.session_state.upload_epoch}"
    index = st.selectbox(
        f"Ảnh đang xem · {len(batch)} ảnh", range(len(batch)),
        format_func=lambda index: f"{index + 1}. {batch[index].name}",
        key=picker_key, disabled=busy,
    )
    with st.container(key="image_navigation"):
        previous, following = st.columns(2, gap="small")
        with previous:
            st.button("Trước", key="previous_image", icon=":material/chevron_left:",
                      disabled=busy or index == 0, on_click=step_image, args=(picker_key, -1), width="stretch")
        with following:
            st.button("Sau", key="next_image", icon=":material/chevron_right:",
                      disabled=busy or index == len(batch) - 1, on_click=step_image, args=(picker_key, 1), width="stretch")
    if not busy:
        finished = sum(item.result is not None for item in batch)
        failed = sum(bool(item.issue) for item in batch)
        if finished or failed:
            summary = f"{finished}/{len(batch)} ảnh có kết quả"
            if failed:
                summary += f" · {failed} ảnh lỗi"
            st.caption(summary)
    return index


def analysis_page():
    batch = st.session_state.batch
    busy = st.session_state.busy
    if not batch:
        with st.container(key="entry_upload"):
            render_upload()
            render_upload_issues()
        return

    with st.container(border=False, key="analysis_workspace"):
        left, center, right = st.columns([1, 4, 1.5], gap="small")

        with left, st.container(border=False, key="input_panel"):
            section_heading("Ảnh đầu vào", "image", large=True)
            index = select_image(batch, busy)
            item = batch[index]
            render_actions(len(batch), busy)
            render_upload_issues()

        with center, st.container(border=False, key="comparison_panel"):
            render_comparison(item)

        with right, st.container(border=False, key="result_panel"):
            section_heading("Kết quả phân tích", "chart", large=True)
            if busy:
                analyze_batch(batch)
                return

            render_downloads(batch, index)
            if item.issue:
                if not item.issue_status:
                    st.error(item.issue)
            elif item.result is not None:
                render_result(item.result)
            else:
                st.info("Bấm Phân tích ảnh để xem kết quả." if len(batch) == 1
                        else "Phân tích tất cả ảnh đã chọn, rồi chọn từng ảnh để xem kết quả.")

        if item.issue_status:
            render_gate_notice(item.issue_status)


analysis_page()
