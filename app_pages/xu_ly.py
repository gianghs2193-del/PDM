"""Bước 3 – Xử lý dữ liệu: gộp vụ thành tuyến, chọn tuyến đủ dữ liệu, thống kê, EDA, đặc trưng.

Đọc bảng tien_xu_ly.tuyen_nam (tuyến × năm báo cáo) do bai_tap_lon/3_xu_ly_du_lieu/tuyen_duong.py ghi vào CSDL.
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bai_tap_lon"))
import csdl  # noqa: E402
from du_lieu import THANG, so, ten_dep  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bai_tap_lon" / "4_mo_hinh_tuyen"))
from mo_hinh_tuyen import loai_tuyen  # noqa: E402


@st.cache_data(show_spinner="Đang đọc bảng tuyến...")
def doc_tuyen() -> pd.DataFrame | None:
    if not csdl.co_bang("tien_xu_ly", "tuyen_nam"):
        return None
    return csdl.doc("tien_xu_ly", "tuyen_nam")


tn = doc_tuyen()
st.title(":material/merge_type: Xử lý dữ liệu")
if tn is None:
    st.warning("Chưa có bảng tuyến. Chạy `bai_tap_lon/3_xu_ly_du_lieu/tuyen_duong.py` trước rồi tải lại trang.")
    st.stop()
st.caption(f"Gộp các vụ đã làm sạch thành tuyến (tỉnh × tên đường đã chuẩn hoá), giai đoạn 15/12/2019 – 14/08/2022 "
           f"({THANG} tháng). Chỉ gồm các vụ xác định được tuyến.")

tuyen = (tn.groupby(["tinh", "ten_chuan"], as_index=False)
         .agg(vung=("vung", "first"), so_vu=("so_vu", "sum"), so_chet=("so_chet", "sum"),
              so_bi_thuong=("so_bi_thuong", "sum"), so_vu_co_chet=("so_vu_co_chet", "sum")))
tuyen["nan_nhan_thang"] = (tuyen["so_chet"] + tuyen["so_bi_thuong"]) / THANG
tuyen["ti_le_co_chet"] = tuyen["so_vu_co_chet"] / tuyen["so_vu"]
tuyen["loai_tuyen"] = loai_tuyen(tuyen["ten_chuan"].astype(str))
tuyen["tuyen"] = tuyen["ten_chuan"].map(ten_dep)

nguong = st.sidebar.slider("Ngưỡng số vụ để giữ tuyến", 1, 30, 10,
                           help="Bài làm dùng 10: tuyến ít vụ thì nạn nhân/tháng dao động mạnh do ngẫu nhiên.")
chon = tuyen[tuyen["so_vu"] >= nguong]

with st.container(horizontal=True):
    st.metric("Dòng tuyến × năm", so(len(tn)), border=True)
    st.metric("Tuyến", so(len(tuyen)), border=True)
    st.metric("Vụ có tuyến", so(tuyen["so_vu"].sum()), border=True)
    st.metric(f"Tuyến từ {nguong} vụ", so(len(chon)), border=True,
              help=f"{chon['so_vu'].sum() / tuyen['so_vu'].sum():.0%} số vụ có tuyến")

tab_ng, tab_mt, tab_pb, tab_tt, tab_eda, tab_bang = st.tabs(
    ["Chọn tuyến đủ dữ liệu", "Thống kê mô tả", "Phân bố và log", "Mức độ tập trung", "Theo loại tuyến, vùng",
     "Bảng tuyến × năm"])

with tab_ng:
    nhom = pd.cut(tuyen["so_vu"], [0, 1, 4, 9, 19, np.inf],
                  labels=["1 vụ", "2–4 vụ", "5–9 vụ", "10–19 vụ", "20 vụ trở lên"]).rename("nhom")
    bang = tuyen.groupby(nhom, observed=False).agg(so_tuyen=("tuyen", "size"), so_vu=("so_vu", "sum")).reset_index()
    bang["ti_le_vu"] = bang["so_vu"] / bang["so_vu"].sum()
    trai, phai = st.columns([2, 3], gap="medium")
    with trai, st.container(border=True, height="stretch"):
        st.subheader("Tuyến theo số vụ")
        st.dataframe(bang, hide_index=True, width="stretch",
                     column_config={"so_vu": "Số vụ", "so_tuyen": "Số tuyến", "ti_le_vu": st.column_config.NumberColumn(
                         "% số vụ", format="percent"), "nhom": "Nhóm"})
        st.caption(f"{(tuyen['so_vu'] == 1).mean():.0%} số tuyến chỉ có 1 vụ. Với 1–2 vụ, một vụ nặng là đủ đẩy "
                   "chỉ số của tuyến lên cao, dù đó có thể chỉ là ngẫu nhiên.")
    with phai, st.container(border=True, height="stretch"):
        st.subheader("Giữ bao nhiêu tuyến ở mỗi ngưỡng")
        dong = pd.DataFrame([{"nguong": n, "so_tuyen": int((tuyen["so_vu"] >= n).sum()),
                              "ti_le_vu": tuyen.loc[tuyen["so_vu"] >= n, "so_vu"].sum() / tuyen["so_vu"].sum()}
                             for n in range(1, 31)])
        nen = alt.Chart(dong).encode(x=alt.X("nguong:Q", title="Ngưỡng số vụ"))
        st.altair_chart(
            (nen.mark_line(color="#14213D").encode(y=alt.Y("so_tuyen:Q", title="Số tuyến giữ lại", scale=alt.Scale(type="log")),
                                                   tooltip=[alt.Tooltip("nguong:Q", title="Ngưỡng"),
                                                            alt.Tooltip("so_tuyen:Q", title="Số tuyến"),
                                                            alt.Tooltip("ti_le_vu:Q", title="% số vụ", format=".0%")])
             + alt.Chart(pd.DataFrame({"v": [nguong]})).mark_rule(color="#F2A541", strokeWidth=2).encode(x="v:Q"))
            .properties(height=280), width="stretch", alt="Số tuyến giữ lại theo ngưỡng số vụ")
        st.caption(f"Ngưỡng {nguong} vụ: giữ {so(len(chon))} tuyến, {chon['so_vu'].sum() / tuyen['so_vu'].sum():.0%} "
                   "số vụ có tuyến. Trục dọc theo thang log.")

with tab_mt:
    cot = {"so_vu": "Số vụ", "so_chet": "Số chết", "so_bi_thuong": "Số bị thương", "nan_nhan_thang": "Nạn nhân/tháng",
           "ti_le_co_chet": "Tỉ lệ vụ có chết"}
    mt = pd.DataFrame({ten: {"Trung bình": chon[c].mean(), "Trung vị": chon[c].median(), "Nhỏ nhất": chon[c].min(),
                             "Lớn nhất": chon[c].max(), "Độ lệch chuẩn": chon[c].std(), "Độ lệch (skew)": chon[c].skew()}
                       for c, ten in cot.items()}).T
    st.dataframe(mt, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in mt.columns})
    st.caption(f"Trên {so(len(chon))} tuyến từ {nguong} vụ. Độ lệch lớn hơn 1 nghĩa là phân bố lệch phải mạnh.")

    st.subheader("Tương quan Spearman")
    tq = chon[list(cot)].rename(columns=cot).corr(method="spearman")
    dai = tq.reset_index(names="a").melt(id_vars="a", var_name="b", value_name="r")
    thu_tu = list(cot.values())
    o = alt.Chart(dai).encode(x=alt.X("b:N", sort=thu_tu, title=None, axis=alt.Axis(labelAngle=0)),
                              y=alt.Y("a:N", sort=thu_tu, title=None))
    st.altair_chart(
        (o.mark_rect().encode(color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]), legend=None),
                              tooltip=[alt.Tooltip("a:N", title=""), alt.Tooltip("b:N", title=""),
                                       alt.Tooltip("r:Q", title="r", format=".2f")])
         + o.mark_text(fontSize=14).encode(text=alt.Text("r:Q", format=".2f"),
                                            color=alt.when((alt.datum.r > 0.6) | (alt.datum.r < -0.6)).then(alt.value("white"))
                                            .otherwise(alt.value("#14213D")))).properties(height=320),
        width="stretch", alt="Ma trận tương quan Spearman giữa các thuộc tính của tuyến")
    st.caption("Số vụ, số chết, số bị thương và nạn nhân/tháng đi cùng nhau, nên chỉ cần một đặc trưng là nạn nhân "
               "mỗi tháng. Tỉ lệ vụ có chết gần như không liên quan tới số vụ.")

with tab_pb:
    dang_log = st.segmented_control("Thang", ["Gốc", "log(1 + x)"], default="log(1 + x)")
    v = chon["nan_nhan_thang"] if dang_log == "Gốc" else np.log1p(chon["nan_nhan_thang"])
    st.altair_chart(
        alt.Chart(pd.DataFrame({"v": v})).mark_bar(color="#14213D").encode(
            x=alt.X("v:Q", bin=alt.Bin(maxbins=24),
                    title="Nạn nhân mỗi tháng" if dang_log == "Gốc" else "log(1 + nạn nhân mỗi tháng)"),
            y=alt.Y("count():Q", title="Số tuyến"),
            tooltip=[alt.Tooltip("count():Q", title="Số tuyến")]).properties(height=320),
        width="stretch", alt="Phân bố nạn nhân mỗi tháng của các tuyến")
    q1, q3 = np.percentile(v, [25, 75])
    st.caption(f"Độ lệch {so(v.skew(), 2)}. IQR: Q1 = {so(q1, 2)}, Q3 = {so(q3, 2)}, ngưỡng trên "
               f"{so(q3 + 1.5 * (q3 - q1), 2)}; {int((v > q3 + 1.5 * (q3 - q1)).sum())} tuyến vượt ngưỡng. "
               "Các tuyến vượt ngưỡng có số nạn nhân cao thật trong dữ liệu, không phải lỗi nhập, nên không xoá mà lấy log "
               "để giảm ảnh hưởng.")

with tab_tt:
    nn = np.sort((chon["so_chet"] + chon["so_bi_thuong"]).to_numpy())[::-1]
    lu = pd.DataFrame({"pt": np.arange(len(nn) + 1) / max(len(nn), 1),
                       "tich_luy": np.concatenate([[0], nn.cumsum() / max(nn.sum(), 1)])})
    st.altair_chart(
        (alt.Chart(lu).mark_line(color="#14213D", strokeWidth=3).encode(
            x=alt.X("pt:Q", title="% số tuyến (xếp từ nhiều nạn nhân nhất)", axis=alt.Axis(format="%")),
            y=alt.Y("tich_luy:Q", title="% nạn nhân cộng dồn", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("pt:Q", title="% tuyến", format=".0%"),
                     alt.Tooltip("tich_luy:Q", title="% nạn nhân", format=".0%")])
         + alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(strokeDash=[6, 4], color="#9AA5B8").encode(x="a:Q", y="a:Q"))
        .properties(height=340), width="stretch", alt="Đường tích luỹ nạn nhân theo tuyến")
    moc = [(p, nn[: int(round(p * len(nn)))].sum() / nn.sum()) for p in (0.1, 0.2, 0.5)]
    st.caption(" · ".join(f"{p:.0%} số tuyến chiếm {s:.0%} số nạn nhân" for p, s in moc)
               + ". Đường càng cong lên trên đường chéo thì nạn nhân càng dồn vào ít tuyến.")

with tab_eda:
    trai, phai = st.columns(2, gap="medium")
    for khung, cot_nhom, tieu_de in [(trai, "loai_tuyen", "Theo loại tuyến"), (phai, "vung", "Theo vùng")]:
        with khung, st.container(border=True, height="stretch"):
            st.subheader(tieu_de)
            g = chon.groupby(cot_nhom).agg(trung_vi=("nan_nhan_thang", "median"), so_tuyen=("tuyen", "size")).reset_index()
            st.altair_chart(
                alt.Chart(g).mark_bar(color="#14213D").encode(
                    y=alt.Y(f"{cot_nhom}:N", sort="-x", title=None),
                    x=alt.X("trung_vi:Q", title="Trung vị nạn nhân mỗi tháng"),
                    tooltip=[alt.Tooltip(f"{cot_nhom}:N", title=""), alt.Tooltip("trung_vi:Q", title="Trung vị", format=".2f"),
                             alt.Tooltip("so_tuyen:Q", title="Số tuyến")]).properties(height=220),
                width="stretch", alt=f"Trung vị nạn nhân mỗi tháng {tieu_de.lower()}")
    st.caption("Dùng trung vị thay vì trung bình vì phân bố lệch phải. Nhóm ít tuyến (vd Tây Nguyên, đường Hồ Chí Minh) "
               "dễ dao động.")

with tab_bang:
    tim = st.text_input("Tìm tuyến", placeholder="vd QL1A")
    hien = tn.assign(tuyen=tn["ten_chuan"].map(ten_dep))
    if tim:
        hien = hien[hien["tuyen"].str.contains(tim.strip(), case=False, regex=False)]
    st.dataframe(hien[["tinh", "tuyen", "nam", "so_vu", "so_chet", "so_bi_thuong", "so_thang", "nan_nhan_thang"]]
                 .sort_values("nan_nhan_thang", ascending=False),
                 hide_index=True, width="stretch", height=440,
                 column_config={"tinh": "Tỉnh", "tuyen": "Tuyến", "nam": st.column_config.NumberColumn("Năm", format="%d"),
                                "so_vu": "Vụ", "so_chet": "Chết", "so_bi_thuong": "Bị thương", "so_thang": "Số tháng",
                                "nan_nhan_thang": st.column_config.NumberColumn("Nạn nhân/tháng", format="%.2f")})
    st.caption("Năm là năm báo cáo (15/12 năm trước – 14/12); năm 2022 có 8 tháng.")
