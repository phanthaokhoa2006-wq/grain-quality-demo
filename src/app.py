import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from database import get_connection, init_db, log_prediction
from features import FEATURE_NAMES, extract_grains_features

FEATURE_LABELS_VI = {
    "area": "Diện tích (px²)",
    "perimeter": "Chu vi (px)",
    "circularity": "Độ tròn",
    "aspect_ratio": "Tỷ lệ dài/rộng",
    "solidity": "Độ đặc",
}

MODEL_PATH = Path("models/rf_model.joblib")


@st.cache_resource
def load_model_bundle(path: Path):
    if not path.exists():
        return None, "rf_model", None
    obj = joblib.load(path)
    if isinstance(obj, dict):
        clf = obj.get("model")
        model_name = obj.get("model_name", "rf_model")
        features = obj.get("features")
        return clf, str(model_name), features
    return obj, "rf_model", None


def is_likely_non_single_grain(contour, img_shape, area_ratio_threshold: float = 0.25):
    h, w = img_shape[:2]
    img_area = max(h * w, 1)
    area = cv2.contourArea(contour)
    area_ratio = area / img_area

    x, y, bw, bh = cv2.boundingRect(contour)
    touches_edge = (x <= 1) or (y <= 1) or ((x + bw) >= (w - 1)) or ((y + bh) >= (h - 1))

    suspicious = touches_edge or (area_ratio > area_ratio_threshold)
    return suspicious, touches_edge, area_ratio


def build_feature_row(feats: dict, feature_cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame([[float(feats.get(k, 0.0)) for k in feature_cols]], columns=feature_cols)


def main():
    st.set_page_config(page_title="Phân loại chất lượng hạt nông sản", layout="wide")
    st.title("Phân loại chất lượng hạt nông sản")

    init_db()
    clf, model_name, model_features = load_model_bundle(MODEL_PATH)
    if clf is None or not hasattr(clf, "predict"):
        st.error(f"Không tải được mô hình hợp lệ từ `{MODEL_PATH}`.")
        return

    feature_cols = list(model_features) if model_features else list(FEATURE_NAMES)

    st.sidebar.header("Cấu hình")
    mode = st.sidebar.radio(
        "Chế độ phân tích",
        ["1 hạt (đơn vật thể)", "Nhiều hạt (tổng hợp %)"],
    )

    uploaded = st.file_uploader(
        "Tải ảnh hạt nông sản (nền tối, tách biệt thì cho kết quả tốt nhất)",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded is None:
        st.info("Hãy tải lên một ảnh để bắt đầu phân tích.")
        return

    suffix = Path(uploaded.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    img_bgr, grains = extract_grains_features(tmp_path)
    if img_bgr is None or not grains:
        st.warning("Không phát hiện được vùng hạt nào trên ảnh.")
        return

    vis_bgr = img_bgr.copy()

    if mode == "1 hạt (đơn vật thể)":
        item = max(grains, key=lambda g: g["features"].get("area", 0))
        feats = item["features"]
        contour = item["contour"]
        hull = cv2.convexHull(contour)

        suspicious, touches_edge, area_ratio = is_likely_non_single_grain(contour, img_bgr.shape)
        if suspicious:
            st.warning(
                f"Ảnh có dấu hiệu không phải 1 hạt đơn lẻ trên nền tối "
                f"(chạm mép={touches_edge}, chiếm {area_ratio * 100:.1f}% ảnh). "
                f"Kết quả đặc trưng hình học có thể bị sai lệch."
            )

        cv2.drawContours(vis_bgr, [contour], -1, (0, 255, 0), 2)
        cv2.drawContours(vis_bgr, [hull], -1, (255, 0, 0), 2)

        x_input = build_feature_row(feats, feature_cols)
        pred_label = clf.predict(x_input)[0]
        confidence = (
            float(np.max(clf.predict_proba(x_input)[0]))
            if hasattr(clf, "predict_proba")
            else 0.0
        )

        feats_clean = {k: float(v) for k, v in feats.items()}
        conn = get_connection()
        try:
            log_prediction(
                conn=conn,
                image_id=None,
                file_name=uploaded.name,
                model_name=model_name,
                predicted_label=str(pred_label),
                confidence=float(confidence),
                feats=feats_clean,
            )
            conn.commit()
        finally:
            conn.close()

        col_img, col_info = st.columns([1.3, 1])
        with col_img:
            st.image(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption("Contour (xanh lá) & Convex Hull (xanh dương)")

        with col_info:
            st.markdown("Kết quả dự đoán")
            st.markdown(f"## {pred_label}")
            st.markdown("Độ tin cậy")
            st.markdown(f"## {confidence * 100:.2f}%")

            df_feats_vi = (
                pd.DataFrame([{k: float(feats.get(k, 0.0)) for k in FEATURE_NAMES}])
                .T.rename(index=FEATURE_LABELS_VI, columns={0: "Giá trị"})
            )
            df_feats_vi.index.name = "Đặc trưng hình học"
            st.dataframe(df_feats_vi, width="stretch")

    else:
        rows = []
        for idx, item in enumerate(grains, start=1):
            feats = item["features"]
            contour = item["contour"]
            hull = cv2.convexHull(contour)

            x, y, bw, bh = cv2.boundingRect(contour)
            touches_edge = (
                (x <= 1)
                or (y <= 1)
                or ((x + bw) >= (img_bgr.shape[1] - 1))
                or ((y + bh) >= (img_bgr.shape[0] - 1))
            )

            x_input = build_feature_row(feats, feature_cols)
            pred_label = clf.predict(x_input)[0]
            confidence = (
                float(np.max(clf.predict_proba(x_input)[0]))
                if hasattr(clf, "predict_proba")
                else 0.0
            )

            cv2.drawContours(vis_bgr, [contour], -1, (0, 255, 0), 2)
            cv2.drawContours(vis_bgr, [hull], -1, (255, 0, 0), 2)

            row = {
                "hat_stt": idx,
                "nhan": str(pred_label),
                "do_tin_cay": round(confidence * 100, 2),
                "cham_mep": touches_edge,
            }
            for k in FEATURE_NAMES:
                row[k] = float(feats.get(k, 0.0))
            rows.append(row)

        df_grains = pd.DataFrame(rows)

        st.subheader("Tỷ lệ chất lượng (%)")
        summary = (df_grains["nhan"].value_counts(normalize=True) * 100).round(2)
        st.bar_chart(summary)

        col_img, col_tbl = st.columns([1.2, 1.8])
        with col_img:
            st.image(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption("Contour (xanh lá) & Convex Hull (xanh dương)")

        with col_tbl:
            df_grains_vi = df_grains.rename(
                columns={
                    "hat_stt": "Hạt số",
                    "nhan": "Nhãn dự đoán",
                    "do_tin_cay": "Độ tin cậy (%)",
                    "cham_mep": "Chạm mép",
                    **FEATURE_LABELS_VI,
                }
            )
            st.dataframe(df_grains_vi, width="stretch")


if __name__ == "__main__":
    main()