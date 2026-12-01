"""Bước 4 – Mô hình hoá: kết quả phân cụm tuyến đường bằng K-Means (k = 3).

Đọc các bảng schema mo_hinh_tuyen do bai_tap_lon/4_mo_hinh_tuyen/mo_hinh_tuyen.py ghi vào CSDL.
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bai_tap_lon"))
import csdl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bai_tap_lon" / "4_mo_hinh_tuyen"))
import gan_nhan as gn  # noqa: E402
from du_lieu import THANG, so, ten_dep  # noqa: E402

NHAN = ["Ít nguy hiểm", "Trung bình", "Nguy hiểm"]
MAU = ["#9AA5B8", "#F2A541", "#14213D"]


@st.cache_data(show_spinner="Đang đọc kết quả phân cụm...")
def doc(ten: str) -> pd.DataFrame | None:
    return csdl.doc("mo_hinh_tuyen", ten) if csdl.co_bang("mo_hinh_tuyen", ten) else None


tuyen, ck, nn, cn, dg = (doc(t) for t in ("nhan_tuyen", "chon_k", "nhan_theo_nam", "chuyen_nhom", "danh_gia_mo_hinh"))


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def mo_hinh() -> dict | None:
    return gn.tai_mo_hinh() if gn.FILE_MO_HINH.exists() else None


st.title(":material/route: Phân cụm tuyến đường")
if tuyen is None:
    st.warning("Chưa có kết quả. Chạy `bai_tap_lon/4_mo_hinh_tuyen/mo_hinh_tuyen.py` trước rồi tải lại trang.")
    st.stop()

tuyen = tuyen.assign(tuyen=lambda d: d["ten_chuan"].map(ten_dep),
                     x=lambda d: np.log1p(d["nan_nhan_thang"].astype(float)))
# K-Means 1 chiều: tâm cụm = trung bình x trong cụm; ngưỡng = điểm giữa hai tâm, đổi về thang gốc
tam = tuyen.groupby("nhan")["x"].mean().reindex(NHAN).to_numpy()
nguong = np.expm1((tam[:-1] + tam[1:]) / 2)

st.caption(f"K-Means (k = 3) trên log(1 + nạn nhân/tháng) của {len(tuyen)} tuyến có từ 10 vụ, "
           f"giai đoạn 15/12/2019 – 14/08/2022 ({THANG} tháng). Tuyến = tỉnh × tên đường đã chuẩn hoá.")


def chi_so(cot: str, mo_hinh_ten: str = "K-Means") -> float | None:
    """Một chỉ số của một mô hình trong bảng danh_gia_mo_hinh."""
    if dg is None or mo_hinh_ten not in set(dg["mo_hinh"]):
        return None
    return float(dg.loc[dg["mo_hinh"] == mo_hinh_ten, cot].iloc[0])


dem = tuyen["nhan"].value_counts().reindex(NHAN, fill_value=0)
with st.container(horizontal=True):
    st.metric("Tuyến được gán nhãn", len(tuyen), border=True)
    st.metric("Tuyến nguy hiểm", int(dem["Nguy hiểm"]), border=True,
              help=f"Trên {so(nguong[1], 2)} nạn nhân mỗi tháng")
    sil = chi_so("silhouette")
    if sil is not None:
        st.metric("Silhouette", so(sil, 2), border=True,
                  help=f"Chia 3 nhóm bằng nhau: {so(chi_so('silhouette', 'Chia 3 nhóm đều'), 2)}")
    giu = chi_so("giu_nguyen_nhan")
    if giu is not None:
        st.metric("Giữ nguyên nhãn 2020 → 2021", f"{giu:.0%}", border=True,
                  help=f"Kappa {so(chi_so('kappa_2020_2021'), 2)}; "
                       f"chia đều: {chi_so('giu_nguyen_nhan', 'Chia 3 nhóm đều'):.0%}")

tab_ds, tab_pb, tab_k, tab_nam, tab_dg, tab_gn = st.tabs(
    ["Danh sách tuyến", "Phân bố và ngưỡng", "Chọn số cụm K", "Theo từng năm", "Đánh giá mô hình", "Gán nhãn tuyến mới"])

with tab_ds:
    with st.container(horizontal=True):
        chon_nhan = st.pills("Nhãn", NHAN, selection_mode="multi", default=NHAN)
        chon_tinh = st.selectbox("Tỉnh", ["Tất cả"] + sorted(tuyen["tinh"].unique()))
        chon_loai = st.selectbox("Loại tuyến", ["Tất cả"] + sorted(tuyen["loai_tuyen"].unique()))
        tim = st.text_input("Tìm tên tuyến", placeholder="vd QL1A")
    loc = tuyen[tuyen["nhan"].isin(chon_nhan or NHAN)]
    if chon_tinh != "Tất cả":
        loc = loc[loc["tinh"] == chon_tinh]
    if chon_loai != "Tất cả":
        loc = loc[loc["loai_tuyen"] == chon_loai]
    if tim:
        loc = loc[loc["tuyen"].str.contains(tim.strip(), case=False, regex=False)]

    st.caption(f"{len(loc)} tuyến · {so(loc['so_vu'].sum())} vụ · {so(loc['so_chet'].sum())} người chết")
    st.dataframe(
        loc[["hang", "tuyen", "tinh", "loai_tuyen", "so_vu", "so_chet", "so_bi_thuong", "nan_nhan_thang", "nhan"]],
        hide_index=True, width="stretch", height=480,
        column_config={
            "hang": st.column_config.NumberColumn("Hạng", width="small"),
            "tuyen": "Tuyến", "tinh": "Tỉnh", "loai_tuyen": "Loại",
            "so_vu": st.column_config.NumberColumn("Vụ"),
            "so_chet": st.column_config.NumberColumn("Chết"),
            "so_bi_thuong": st.column_config.NumberColumn("Bị thương"),
            "nan_nhan_thang": st.column_config.ProgressColumn(
                "Nạn nhân/tháng", format="%.2f", min_value=0, max_value=float(tuyen["nan_nhan_thang"].max())),
            "nhan": "Nhãn",
        },
    )
    st.download_button("Tải danh sách đang lọc (CSV)", loc.drop(columns=["x"]).to_csv(index=False).encode("utf-8-sig"),
                       file_name="nhan_tuyen.csv", mime="text/csv", icon=":material/download:")
    st.caption("Tên đường phố đã bỏ dấu khi chuẩn hoá nên hiển thị không dấu.")

with tab_pb:
    with st.container(border=True):
        st.subheader("Mỗi chấm là một tuyến")
        st.caption(f"Trục ngang theo thang log(1 + x), đúng thang K-Means dùng. Hai vạch là ngưỡng "
                   f"{so(nguong[0], 2)} và {so(nguong[1], 2)} nạn nhân mỗi tháng.")
        rng = np.random.default_rng(0)
        diem = tuyen.assign(lech=rng.uniform(-0.4, 0.4, len(tuyen)))
        mau = alt.Scale(domain=NHAN, range=MAU)
        cham = alt.Chart(diem).mark_circle(size=60, opacity=0.8).encode(
            x=alt.X("nan_nhan_thang:Q", title="Nạn nhân mỗi tháng (thang log)",
                    scale=alt.Scale(type="symlog", constant=1)),
            y=alt.Y("nhan:N", sort=NHAN[::-1], title=None),
            yOffset=alt.YOffset("lech:Q", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color("nhan:N", scale=mau, legend=None),
            tooltip=[alt.Tooltip("tuyen:N", title="Tuyến"), alt.Tooltip("tinh:N", title="Tỉnh"),
                     alt.Tooltip("nan_nhan_thang:Q", title="Nạn nhân/tháng", format=".2f"),
                     alt.Tooltip("so_vu:Q", title="Vụ"), alt.Tooltip("so_chet:Q", title="Chết"),
                     alt.Tooltip("nhan:N", title="Nhãn")],
        )
        vach = alt.Chart(pd.DataFrame({"v": nguong})).mark_rule(strokeDash=[6, 4], color="#3D4658").encode(x="v:Q")
        st.altair_chart((cham + vach).properties(height=300), width="stretch",
                        alt="Phân bố nạn nhân mỗi tháng của các tuyến, tô màu theo nhãn K-Means")

    trai, phai = st.columns(2, gap="medium")
    with trai, st.container(border=True, height="stretch"):
        st.subheader("Hồ sơ ba cụm")
        hs = tuyen.groupby("nhan").agg(tuyen=("tuyen", "size"), vu_tb=("so_vu", "mean"), chet=("so_chet", "sum"),
                                       bi_thuong=("so_bi_thuong", "sum"),
                                       nn_thang=("nan_nhan_thang", "mean")).reindex(NHAN)
        hs["chet_pct"] = hs["chet"] / hs["chet"].sum()
        st.dataframe(
            hs.reset_index(), hide_index=True, width="stretch",
            column_config={"nhan": "Nhãn", "tuyen": "Số tuyến",
                           "vu_tb": st.column_config.NumberColumn("Vụ / tuyến", format="%.1f"),
                           "chet": "Tổng chết", "bi_thuong": "Tổng bị thương",
                           "nn_thang": st.column_config.NumberColumn("Nạn nhân/tháng TB", format="%.2f"),
                           "chet_pct": st.column_config.NumberColumn("% người chết", format="percent")})
        st.caption(f"Nhóm nguy hiểm chiếm {dem['Nguy hiểm'] / len(tuyen):.0%} số tuyến nhưng "
                   f"{hs.loc['Nguy hiểm', 'chet_pct']:.0%} số người chết của các tuyến được gán nhãn.")
    with phai, st.container(border=True, height="stretch"):
        st.subheader("Nhãn theo loại tuyến")
        lt = tuyen.groupby(["loai_tuyen", "nhan"]).size().rename("n").reset_index()
        thu_tu = tuyen["loai_tuyen"].value_counts().index.tolist()
        st.altair_chart(
            alt.Chart(lt).mark_bar().encode(
                y=alt.Y("loai_tuyen:N", sort=thu_tu, title=None),
                x=alt.X("n:Q", title="Số tuyến"),
                color=alt.Color("nhan:N", scale=mau, sort=NHAN, legend=alt.Legend(title=None, orient="bottom")),
                order=alt.Order("thu:Q"),
                tooltip=[alt.Tooltip("loai_tuyen:N", title="Loại"), alt.Tooltip("nhan:N", title="Nhãn"),
                         alt.Tooltip("n:Q", title="Số tuyến")],
            ).transform_calculate(thu=f"indexof({NHAN}, datum.nhan)").properties(height=240),
            width="stretch", alt="Số tuyến mỗi nhãn theo loại tuyến")

    if "nhan_chia_deu" in tuyen:
        with st.container(border=True):
            st.subheader("K-Means so với chia 3 nhóm bằng nhau")
            sosanh = pd.DataFrame({
                "Nhãn": NHAN,
                "K-Means": tuyen["nhan"].value_counts().reindex(NHAN, fill_value=0).to_numpy(),
                "Chia đều": tuyen["nhan_chia_deu"].value_counts().reindex(NHAN, fill_value=0).to_numpy()})
            c1, c2 = st.columns([2, 3], gap="medium")
            c1.dataframe(sosanh, hide_index=True, width="stretch")
            if dg is not None:
                ten_cs = {"silhouette": "Silhouette (cao = tốt)", "davies_bouldin": "Davies–Bouldin (thấp = tốt)",
                          "calinski_harabasz": "Calinski–Harabasz (cao = tốt)",
                          "giu_nguyen_nhan": "Giữ nguyên nhãn 2020 → 2021", "kappa_2020_2021": "Kappa 2020 – 2021"}
                bang = pd.DataFrame({"Chỉ số": list(ten_cs.values()),
                                     "K-Means": [chi_so(c) for c in ten_cs],
                                     "Chia đều": [chi_so(c, "Chia 3 nhóm đều") for c in ten_cs]})
                c2.dataframe(bang, hide_index=True, width="stretch",
                             column_config={"K-Means": st.column_config.NumberColumn(format="%.2f"),
                                            "Chia đều": st.column_config.NumberColumn(format="%.2f")})

with tab_k:
    if ck is None:
        st.info("Chưa có bảng chon_k.")
    else:
        trai, phai = st.columns([3, 2], gap="medium")
        with trai, st.container(border=True, height="stretch"):
            st.subheader("Đường khuỷu tay")
            nen = alt.Chart(ck).encode(x=alt.X("k:O", title="Số cụm K", axis=alt.Axis(labelAngle=0)),
                                       y=alt.Y("inertia:Q", title="Inertia"))
            diem_k3 = alt.Chart(ck[ck["k"] == 3]).mark_point(size=160, filled=True, color="#F2A541").encode(
                x="k:O", y="inertia:Q")
            st.altair_chart(
                (nen.mark_line(color="#14213D") + nen.mark_point(filled=True, color="#14213D").encode(
                    tooltip=[alt.Tooltip("k:O", title="K"), alt.Tooltip("inertia:Q", title="Inertia", format=".2f")])
                 + diem_k3).properties(height=300),
                width="stretch", alt="Inertia theo số cụm K, K = 3 được tô màu")
        with phai, st.container(border=True, height="stretch"):
            st.subheader("Các chỉ số")
            st.dataframe(ck, hide_index=True, width="stretch",
                         column_config={"k": "K", "inertia": st.column_config.NumberColumn("Inertia", format="%.2f"),
                                        "silhouette": st.column_config.NumberColumn("Silhouette", format="%.2f"),
                                        "davies_bouldin": st.column_config.NumberColumn("Davies–Bouldin", format="%.2f"),
                                        "cum_nho_nhat": "Cụm nhỏ nhất"})
            st.caption("Chọn K = 3 vì bài toán cần ba mức. Từ 2 lên 3 inertia giảm một nửa; silhouette gần bằng K = 2; "
                       f"từ K = 4 xuất hiện cụm chỉ {int(ck.loc[ck['k'] == 4, 'cum_nho_nhat'].iloc[0])} tuyến.")

with tab_nam:
    if nn is None:
        st.info("Chưa có bảng nhan_theo_nam.")
    else:
        nn = nn.assign(tuyen=lambda d: d["ten_chuan"].map(ten_dep), nam=lambda d: d["nam"].astype(int))
        st.caption(f"Năm báo cáo 15/12 – 14/12; năm 2022 có 8 tháng. Mỗi năm xếp lại các tuyến theo cùng ngưỡng "
                   f"{so(nguong[0], 2)} và {so(nguong[1], 2)} nạn nhân mỗi tháng.")
        trai, phai = st.columns(2, gap="medium")
        with trai, st.container(border=True, height="stretch"):
            st.subheader("Số tuyến mỗi nhãn theo năm")
            dn = nn.groupby(["nam", "nhan_nam"]).size().rename("n").reset_index()
            st.altair_chart(
                alt.Chart(dn).mark_bar().encode(
                    x=alt.X("nam:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("n:Q", title="Số tuyến"),
                    color=alt.Color("nhan_nam:N", scale=alt.Scale(domain=NHAN, range=MAU), sort=NHAN,
                                    legend=alt.Legend(title=None, orient="bottom")),
                    order=alt.Order("thu:Q"),
                    tooltip=[alt.Tooltip("nam:O", title="Năm"), alt.Tooltip("nhan_nam:N", title="Nhãn"),
                             alt.Tooltip("n:Q", title="Số tuyến")],
                ).transform_calculate(thu=f"indexof({NHAN}, datum.nhan_nam)").properties(height=280),
                width="stretch", alt="Số tuyến mỗi nhãn theo từng năm")
            lien = nn[nn["nhan_nam"] == "Nguy hiểm"].groupby(["tinh", "ten_chuan"]).size()
            st.caption(f"{int((lien == nn['nam'].nunique()).sum())} tuyến nguy hiểm liên tục cả "
                       f"{nn['nam'].nunique()} năm.")
        with phai, st.container(border=True, height="stretch"):
            st.subheader("Chuyển nhóm giữa hai năm")
            if cn is not None:
                cap = st.segmented_control("Giai đoạn", [f"{a} → {b}" for a, b in
                                                         cn[["tu_nam", "den_nam"]].drop_duplicates().itertuples(index=False)],
                                           default=f"{int(cn['tu_nam'].min())} → {int(cn['tu_nam'].min()) + 1}")
                if cap:
                    a, b = (int(v) for v in cap.split(" → "))
                    m = cn[(cn["tu_nam"] == a) & (cn["den_nam"] == b)]
                    st.altair_chart(
                        alt.Chart(m).mark_rect().encode(
                            x=alt.X("den:N", sort=NHAN, title=f"Nhãn {b}", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("tu:N", sort=NHAN, title=f"Nhãn {a}"),
                            color=alt.Color("so_tuyen:Q", scale=alt.Scale(scheme="blues"), legend=None),
                            tooltip=[alt.Tooltip("tu:N", title=f"Năm {a}"), alt.Tooltip("den:N", title=f"Năm {b}"),
                                     alt.Tooltip("so_tuyen:Q", title="Số tuyến")],
                        ).properties(height=240)
                        + alt.Chart(m).mark_text(fontSize=16).encode(
                            x=alt.X("den:N", sort=NHAN), y=alt.Y("tu:N", sort=NHAN), text="so_tuyen:Q",
                            color=alt.when(alt.datum.so_tuyen > 60).then(alt.value("white")).otherwise(alt.value("#14213D"))),
                        width="stretch", alt=f"Số tuyến chuyển nhãn từ {a} sang {b}")
                    giu_nhom = m.loc[m["tu"] == m["den"], "so_tuyen"].sum() / m["so_tuyen"].sum()
                    st.caption(f"Giữ nguyên nhóm: {giu_nhom:.0%}. Ô chéo là tuyến không đổi nhãn.")

        with st.container(border=True):
            st.subheader("Xem một tuyến qua các năm")
            ds = tuyen.sort_values("hang")
            nhan_chon = st.selectbox("Tuyến", ds["tinh"] + " · " + ds["tuyen"], index=0)
            tinh, ten = nhan_chon.split(" · ", 1)
            khoa = ds.loc[(ds["tinh"] == tinh) & (ds["tuyen"] == ten), "ten_chuan"].iloc[0]
            mot = nn[(nn["tinh"] == tinh) & (nn["ten_chuan"] == khoa)]
            duong = alt.Chart(mot).encode(x=alt.X("nam:O", title=None, axis=alt.Axis(labelAngle=0)),
                                          y=alt.Y("nan_nhan_thang:Q", title="Nạn nhân mỗi tháng"))
            vach_nam = alt.Chart(pd.DataFrame({"v": nguong})).mark_rule(strokeDash=[6, 4], color="#9AA5B8").encode(
                y="v:Q")
            st.altair_chart(
                (vach_nam + duong.mark_line(color="#14213D") + duong.mark_point(size=120, filled=True).encode(
                    color=alt.Color("nhan_nam:N", scale=alt.Scale(domain=NHAN, range=MAU),
                                    legend=alt.Legend(title=None, orient="bottom")),
                    tooltip=[alt.Tooltip("nam:O", title="Năm"),
                             alt.Tooltip("nan_nhan_thang:Q", title="Nạn nhân/tháng", format=".2f"),
                             alt.Tooltip("nhan_nam:N", title="Nhãn")])).properties(height=260),
                width="stretch", alt=f"Nạn nhân mỗi tháng của {nhan_chon} qua các năm")

with tab_dg:
    if dg is None:
        st.info("Chưa có bảng danh_gia_mo_hinh. Chạy lại mo_hinh_tuyen.py.")
    else:
        st.caption(f"Cùng {len(tuyen)} tuyến, cùng đặc trưng log(1 + nạn nhân/tháng). Giữ nhãn và kappa: gán nhãn riêng "
                   "năm 2020 và 2021 rồi so (tuyến có từ 5 vụ trong một trong hai năm).")
        bang = dg.assign(co_cum=lambda d: d["it_nguy_hiem"].astype(str) + " / " + d["trung_binh"].astype(str)
                         + " / " + d["nguy_hiem"].astype(str))
        st.dataframe(
            bang[["mo_hinh", "co_cum", "silhouette", "davies_bouldin", "calinski_harabasz", "ari_k_means",
                  "giu_nguyen_nhan", "kappa_2020_2021"]],
            hide_index=True, width="stretch",
            column_config={
                "mo_hinh": "Mô hình", "co_cum": "Ít NH / TB / NH",
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.3f", help="Càng gần 1 càng tách rõ"),
                "davies_bouldin": st.column_config.NumberColumn("Davies–Bouldin", format="%.3f", help="Càng nhỏ càng tốt"),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski–Harabasz", format="%.0f",
                                                                   help="Càng lớn càng tốt"),
                "ari_k_means": st.column_config.NumberColumn("ARI với K-Means", format="%.2f"),
                "giu_nguyen_nhan": st.column_config.ProgressColumn("Giữ nhãn 2020 → 2021", format="percent",
                                                                   min_value=0, max_value=1),
                "kappa_2020_2021": st.column_config.NumberColumn("Kappa", format="%.2f"),
            })
        trai, phai = st.columns([3, 2], gap="medium")
        with trai, st.container(border=True, height="stretch"):
            st.subheader("Tách cụm và độ bền")
            diem = alt.Chart(dg).encode(
                x=alt.X("silhouette:Q", title="Silhouette (tách cụm)", scale=alt.Scale(zero=False, padding=30)),
                y=alt.Y("giu_nguyen_nhan:Q", title="Giữ nhãn 2020 → 2021", axis=alt.Axis(format="%"),
                        scale=alt.Scale(zero=False, padding=30)),
                tooltip=[alt.Tooltip("mo_hinh:N", title="Mô hình"),
                         alt.Tooltip("silhouette:Q", title="Silhouette", format=".3f"),
                         alt.Tooltip("giu_nguyen_nhan:Q", title="Giữ nhãn", format=".0%"),
                         alt.Tooltip("calinski_harabasz:Q", title="CH", format=".0f")])
            st.altair_chart(
                (diem.mark_point(size=140, filled=True).encode(
                    color=alt.when(alt.datum.mo_hinh == "K-Means").then(alt.value("#14213D"))
                    .otherwise(alt.value("#9AA5B8")))
                 + diem.mark_text(dx=12, align="left", fontSize=13, color="#3D4658").encode(text="mo_hinh:N")
                 ).properties(height=300),
                width="stretch", alt="Silhouette và tỉ lệ giữ nhãn của năm cách phân cụm")
        with phai, st.container(border=True, height="stretch"):
            st.subheader("Vì sao vẫn chọn K-Means")
            st.markdown(
                "- K-Means, AHC Ward và GMM tách cụm gần như ngang nhau; K-Means có Calinski–Harabasz cao nhất.\n"
                "- Ranh giới cứng: hai ngưỡng nạn nhân/tháng, ai cũng tự tra được nhãn.\n"
                "- **GMM giữ nhãn qua năm tốt hơn** K-Means; nếu cần nhãn ổn định hơn thì GMM là hướng thử tiếp.\n"
                "- AHC average giữ nhãn cao chỉ vì dồn gần hết tuyến vào một cụm (nhóm nguy hiểm còn 9 tuyến).")

        st.subheader("Đánh giá theo mục tiêu")
        nh = tuyen[tuyen["nhan"] == "Nguy hiểm"]
        it = tuyen[tuyen["nhan"] == "Ít nguy hiểm"]
        with st.container(horizontal=True):
            st.metric("Người chết nằm trên tuyến nguy hiểm", f"{nh['so_chet'].sum() / tuyen['so_chet'].sum():.0%}",
                      border=True, help=f"{len(nh)} tuyến = {len(nh) / len(tuyen):.0%} số tuyến được gán nhãn")
            if nn is not None:
                so_nam = nn[nn["nhan_nam"] == "Nguy hiểm"].groupby(["tinh", "ten_chuan"]).size()
                so_nam = so_nam.reindex(pd.MultiIndex.from_frame(nh[["tinh", "ten_chuan"]]), fill_value=0)
                st.metric("Tuyến nguy hiểm giữ nhãn ≥ 2 năm", f"{int((so_nam >= 2).sum())} / {len(nh)}", border=True,
                          help=f"Cả {nn['nam'].nunique()} năm: {int((so_nam == nn['nam'].nunique()).sum())} tuyến")
            st.metric("Tuyến ít nguy hiểm có ≥ 10 người chết", int((it["so_chet"] >= 10).sum()), border=True,
                      help="Giới hạn: nhãn đo tổng nạn nhân mỗi tháng, không riêng số người chết")

with tab_gn:
    m = mo_hinh()
    if m is None:
        st.info("Chưa có mo_hinh_k_means.joblib. Chạy lại mo_hinh_tuyen.py.")
    else:
        st.caption(f"Mô hình huấn luyện ngày {m['ngay_huan_luyen']} trên {m['so_tuyen']} tuyến ({m['giai_doan']}), "
                   f"scikit-learn {m['sklearn']}. Số vụ tối thiểu: {m['toi_thieu_vu']} vụ cho {m['so_thang']:g} tháng, "
                   "tỉ lệ theo số tháng.")
        trai, phai = st.columns(2, gap="medium")
        with trai, st.container(border=True, height="stretch"):
            st.subheader("Một tuyến")
            c1, c2 = st.columns(2)
            vu = c1.number_input("Số vụ", min_value=0, value=30, step=1)
            thang = c2.number_input("Số tháng", min_value=1, value=12, step=1)
            chet = c1.number_input("Số người chết", min_value=0, value=20, step=1)
            bt = c2.number_input("Số người bị thương", min_value=0, value=40, step=1)
            kq = gn.gan_nhan(chet, bt, thang, vu, m)
            st.metric("Nhãn", kq, border=True,
                      help=f"{(chet + bt) / thang:.2f} nạn nhân/tháng; ngưỡng {so(m['nguong'][0], 2)} và {so(m['nguong'][1], 2)}")
            if kq == gn.CHUA_DU:
                st.caption(f"Cần ít nhất {gn.toi_thieu_vu(thang, m)} vụ cho {thang} tháng.")
        with phai, st.container(border=True, height="stretch"):
            st.subheader("Cả bảng và theo dõi")
            f = st.file_uploader("CSV có cột so_vu, so_chet, so_bi_thuong, so_thang (thêm tinh, ten_chuan nếu có)",
                                 type="csv")
            if f is not None:
                try:
                    moi = pd.read_csv(f)
                    kq = gn.gan_nhan_bang(moi, m)
                    td = gn.theo_doi(moi, m)
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.dataframe(kq, hide_index=True, width="stretch", height=240)
                    st.download_button("Tải kết quả CSV", kq.to_csv(index=False).encode("utf-8-sig"),
                                       "nhan_tuyen_moi.csv", "text/csv", icon=":material/download:")
                    st.dataframe(td, hide_index=True, width="stretch",
                                 column_config={"chi_so": "Chỉ số", "luc_huan_luyen": "Lúc huấn luyện",
                                                "du_lieu_moi": "Dữ liệu mới", "chenh": "Chênh",
                                                "canh_bao": st.column_config.CheckboxColumn("Cảnh báo")})
                    if td["canh_bao"].any():
                        st.warning("Phân bố đã lệch so với lúc huấn luyện: nên chạy lại tuyen_duong.py và "
                                   "mo_hinh_tuyen.py trên toàn bộ dữ liệu.")
                    else:
                        st.success("Tỉ lệ nhãn và ngưỡng chưa lệch đáng kể: dùng tiếp mô hình hiện tại.")
