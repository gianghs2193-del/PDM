import pandas as pd
import streamlit as st

from du_lieu import doc_du_lieu, so

df = doc_du_lieu()

st.title(":material/traffic: Tai nạn giao thông đường bộ Việt Nam")
st.markdown(
    "Dự án khai thác dữ liệu trên **33 nghìn vụ tai nạn** được ghi nhận từ 15/12/2019 đến 14/08/2022. "
    "Mục tiêu là xếp các tuyến đường (tỉnh × tên đường) vào ba mức Ít nguy hiểm / Trung bình / Nguy hiểm "
    "bằng phân cụm K-Means trên số nạn nhân mỗi tháng."
)

with st.container(horizontal=True):
    st.metric("Số vụ tai nạn", so(len(df)), border=True)
    st.metric("Người chết", so(df["so_chet"].sum()), border=True)
    st.metric("Người bị thương", so(df["so_bi_thuong"].sum()), border=True)
    st.metric("Tỉnh/thành", df["tinh"].nunique(), border=True)
    st.metric("Thuộc tính thu thập", 55, border=True)

trai, phai = st.columns([3, 2], gap="large")

with trai:
    st.subheader("Câu hỏi phân tích")
    st.table(
        pd.DataFrame(
            {
                "Câu hỏi": [
                    "Tai nạn phân bố thế nào theo thời gian, địa bàn, loại đường?",
                    "Tuyến đường nào nguy hiểm, ở mức nào?",
                    "Mức nguy hiểm của tuyến có giữ nguyên qua các năm?",
                ],
                "Kỹ thuật": ["Thống kê mô tả, trực quan hoá", "Phân cụm K-Means (k = 3)",
                             "So sánh nhãn theo năm (Cohen's kappa)"],
            },
            index=range(1, 4),
        ),
        alt="Ba câu hỏi phân tích và kỹ thuật khai thác",
    )

with phai:
    st.subheader("Tiến độ")
    with st.container(border=True):
        for ten, mo_ta in [
            ("Bước 1 · Thu thập dữ liệu", "Tải, đọc, tích hợp 3 file Excel; kiểm tra chất lượng; lưu trữ"),
            ("Bước 2 · Tiền xử lý", "Trùng lặp, thiếu, chuẩn hoá tên tuyến, giá trị bất thường, định dạng"),
            ("Bước 3 · Xử lý dữ liệu", "Gộp vụ thành tuyến, thống kê, EDA, tạo đặc trưng nạn nhân/tháng"),
            ("Bước 4 · Mô hình hoá", "K-Means k = 3: chọn K, huấn luyện, đánh giá, gán nhãn tuyến"),
        ]:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{ten}**")
                st.badge("Hoàn thành", icon=":material/check:", color="green")
            st.caption(mo_ta)

st.subheader("Nguồn dữ liệu")
st.dataframe(
    pd.DataFrame(
        {
            "File": ["bcthdb_thong_tin_tong_hop(2020).xlsx", "bcthdb_thong_tin_tong_hop(2021).xlsx",
                     "bcthdb_thong_tin_tong_hop(8T2022).xlsx"],
            "Kỳ báo cáo": ["15/12/2019 – 14/12/2020", "15/12/2020 – 14/12/2021", "15/12/2021 – 14/08/2022"],
            "Số vụ": [14276, 11408, 7402],
            "Số cột gốc": [138, 138, 12],
            "Thuộc tính có": ["55/55", "55/55", "11/55"],
        }
    ),
    hide_index=True,
    alt="Ba file Excel nguồn",
)
st.caption(
    "Dữ liệu ở mức từng vụ, phạm vi toàn quốc. File 2022 chỉ có thông tin cơ bản (thời gian, địa điểm, "
    "thương vong), nên các phân tích về điều kiện xảy ra tai nạn dùng dữ liệu 2020–2021."
)
st.link_button("Thư mục Google Drive gốc", "https://drive.google.com/drive/folders/1V--WoKpABVX5qaAwLwhHRF_dTOqM-1LI",
               icon=":material/folder_open:")
