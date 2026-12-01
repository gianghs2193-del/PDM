"""App Streamlit của dự án: tai nạn giao thông đường bộ Việt Nam (Nhóm 6)."""
import sys

import streamlit as st

# Bấm Run / gõ `python TNGT.py` -> tự chuyển sang `streamlit run TNGT.py`
if __name__ == "__main__" and not st.runtime.exists():
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", __file__]
    sys.exit(cli.main())

st.set_page_config(page_title="Dự án TNGT Việt Nam", page_icon=":material/traffic:", layout="wide")

trang = st.navigation(
    {
        "Dự án": [
            st.Page("app_pages/tong_quan.py", title="Tổng quan", icon=":material/home:", default=True),
        ],
        "Bước 1 – Thu thập dữ liệu": [
            st.Page("app_pages/thu_thap.py", title="Thu thập & tích hợp", icon=":material/download:"),
            st.Page("app_pages/chat_luong.py", title="Chất lượng dữ liệu", icon=":material/fact_check:"),
            st.Page("app_pages/kham_pha.py", title="Khám phá nhanh", icon=":material/bar_chart:"),
            st.Page("app_pages/tu_dien.py", title="Từ điển & tải về", icon=":material/menu_book:"),
        ],
        "Bước 2 – Tiền xử lý": [
            st.Page("app_pages/tien_xu_ly.py", title="Tiền xử lý dữ liệu", icon=":material/cleaning_services:"),
        ],
        "Bước 3 – Xử lý dữ liệu": [
            st.Page("app_pages/xu_ly.py", title="Gộp tuyến và phân tích", icon=":material/merge_type:"),
        ],
        "Bước 4 – Mô hình hoá": [
            st.Page("app_pages/phan_cum.py", title="Phân cụm tuyến đường", icon=":material/route:"),
        ],
    }
)

with st.sidebar:
    st.caption("Môn Khai thác dữ liệu · Bài tập lớn")
    st.caption("Nguồn: hệ thống báo cáo TNGT đường bộ của lực lượng CSGT")

trang.run()
