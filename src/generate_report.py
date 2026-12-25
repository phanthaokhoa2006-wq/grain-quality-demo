from pathlib import Path
from docx import Document
from database import DB_PATH, get_connection

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DOC = BASE_DIR / "Bao_cao_phan_loai_hat.docx"

def main():
    doc = Document()
    doc.add_heading("BÁO CÁO ĐỀ TÀI: PHÂN LOẠI CHẤT LƯỢNG HẠT NÔNG SẢN", level=1)

    doc.add_heading("1. Phương pháp trích chọn đặc trưng", level=2)
    doc.add_paragraph(
        "Hệ thống sử dụng duy nhất nhóm đặc trưng hình học (Geometric / Shape Descriptors) "
        "rút trích từ contour lớn nhất trên ảnh nền tối: Area, Perimeter, Circularity, "
        "Aspect Ratio và Solidity."
    )

    doc.add_heading("2. Thuật toán phân lớp", level=2)
    doc.add_paragraph("Sử dụng Decision Tree / Random Forest trên tập train/test tách biệt.")

    doc.add_heading("3. Thống kê cơ sở dữ liệu SQLite", level=2)
    with get_connection(DB_PATH) as conn:
        img_count = conn.execute("SELECT COUNT(*) AS c FROM images").fetchone()["c"]
        pred_count = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
        rows = conn.execute(
            "SELECT predicted_label, COUNT(*) AS c FROM predictions GROUP BY predicted_label"
        ).fetchall()

    doc.add_paragraph(f"Tổng số ảnh đã lưu: {img_count}")
    doc.add_paragraph(f"Tổng số lượt dự đoán trong lịch sử: {pred_count}")

    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Nhãn dự đoán"
    table.rows[0].cells[1].text = "Số lượng"
    for r in rows:
        cells = table.add_row().cells
        cells[0].text = str(r["predicted_label"])
        cells[1].text = str(r["c"])

    doc.save(OUT_DOC)
    print(f"Đã xuất báo cáo: {OUT_DOC}")

if __name__ == "__main__":
    main()
