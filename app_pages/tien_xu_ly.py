"""Bước 2 – Tiền xử lý: so dữ liệu thô với dữ liệu đã làm sạch.

Đọc bảng thu_thap.bang_loi (thô) và tien_xu_ly.tai_nan_loi_sach, tai_nan_mo_rong_sach, ten_duong_chuan (sạch)
do bai_tap_lon/2_tien_xu_ly/tien_xu_ly.py và bai_tap_lon/3_xu_ly_du_lieu/tuyen_duong.py ghi vào CSDL.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

GOC = Path(__file__).resolve().parents[1] / "bai_tap_lon"
sys.path.insert(0, str(GOC))
import csdl  # noqa: E402
from du_lieu import so  # noqa: E402

KHOA = ["nguon", "dong_goc"]
KHONG_RO = "Không rõ"
B2 = GOC / "2_tien_xu_ly"
B3 = GOC / "3_xu_ly_du_lieu"


@st.cache_data(show_spinner="Đang đọc dữ liệu...")
def doc(schema: str, ten: str) -> pd.DataFrame | None:
    return csdl.doc(schema, ten) if csdl.co_bang(schema, ten) else None


@st.cache_data
def doc_txt(ten: str) -> str | None:
    p = B2 / ten if (B2 / ten).exists() else B3 / ten
    return p.read_text(encoding="utf-8") if p.exists() else None


def dem(df: pd.DataFrame | None, cot: str) -> int:
    return int(pd.to_numeric(df[cot], errors="coerce").fillna(0).sum()) if df is not None and cot in df else 0


tho, sach = doc("thu_thap", "bang_loi"), doc("tien_xu_ly", "tai_nan_loi_sach")
mr, td = doc("tien_xu_ly", "tai_nan_mo_rong_sach"), doc("tien_xu_ly", "ten_duong_chuan")

st.title(":material/cleaning_services: Tiền xử lý dữ liệu")
if tho is None or sach is None:
    st.warning("Chưa có dữ liệu. Chạy `thu_thap.py` rồi `tien_xu_ly.py` trước, sau đó tải lại trang.")
    st.stop()
st.caption("Sửa và chọn ở mức từng vụ: thiếu, trùng, tên tuyến, giá trị bất thường, định dạng. "
           "Không vụ nào bị sửa số người chết hay bị thương.")

with st.container(horizontal=True):
    st.metric("Vụ trước", so(len(tho)), border=True)
    st.metric("Vụ sau", so(len(sach)), delta=f"{len(sach) - len(tho)} vụ", delta_color="off", border=True,
              help="Bỏ các vụ trùng và vụ không có thông tin địa điểm")
    st.metric("Giờ đã sửa", so(dem(sach, "gio_da_sua")), border=True, help="Giờ thiếu dấu hai chấm, vd 18:0030")
    if td is not None:
        st.metric("Tên đường", f"{so(td['ten_goc'].nunique())} → {so(td['ten_chuan'].nunique())}", border=True,
                  help="Số cách viết trong cột tên đường → số tên đã chuẩn hoá")

tab_buoc, tab_ss, tab_ten, tab_co, tab_bc = st.tabs(
    ["Sáu việc", "So trước → sau", "Chuẩn hoá tên tuyến", "Cờ kiểm tra", "Báo cáo chạy"])

with tab_buoc:
    k_tho = set(zip(tho["nguon"].astype(str), tho["dong_goc"].astype(str)))
    k_sach = set(zip(sach["nguon"].astype(str), sach["dong_goc"].astype(str)))
    bo = len(k_tho - k_sach)
    bang = pd.DataFrame([
        ("2.1", "Dữ liệu thiếu", "Trống vì không có → 0; không ghi nhận → \"Không rõ\"; tên đường trống → tìm ở cột km, địa điểm",
         f"{so(int(sach['ten_duong'].isna().sum()))} vụ trống tên đường"),
        ("2.2", "Trùng lặp", "Bỏ vụ trùng hoàn toàn và vụ nhập nhiều lần; giữ bản đầy đủ hơn", f"{bo} vụ bị bỏ"),
        ("2.3", "Chuẩn hoá tên tuyến", "Gộp các cách viết của cùng một tuyến (Quốc lộ 1A, QL1A, QL 1 → QL1A)",
         f"{so(td['ten_goc'].nunique())} → {so(td['ten_chuan'].nunique())} tên" if td is not None else "—"),
        ("2.4", "Giá trị bất thường", "Thiệt hại, số bị can vô lý → để trống, gắn cờ; không xoá vụ nào",
         f"{dem(mr, 'thiet_hai_ngoai_lai') + dem(mr, 'so_bi_can_ngoai_lai')} ô"),
        ("2.5", "Định dạng, kiểu", "Sửa giờ, dấu thanh, Unicode, chữ hoa thường, chính tả", f"{dem(sach, 'gio_da_sua')} giờ đã sửa"),
        ("2.6", "Chọn thuộc tính", "Giữ cột phục vụ bài toán tuyến: tỉnh, tên đường, ngày, số chết, bị thương, cấp đường…",
         f"{sach.shape[1]} cột bảng lõi"),
    ], columns=["Bước", "Việc", "Cách làm", "Kết quả"])
    st.dataframe(bang, hide_index=True, width="stretch")

with tab_ss:
    cot = st.selectbox("Cột", [c for c in ["gio", "tinh", "huyen", "xa", "ten_duong", "km", "dia_diem", "cap_duong",
                                            "khu_vuc"] if c in tho and c in sach])
    gop = tho[KHOA + [cot]].merge(sach[KHOA + [cot]], on=KHOA, suffixes=("_truoc", "_sau"))
    truoc = gop[f"{cot}_truoc"].astype("string").fillna("(trống)")
    sau = gop[f"{cot}_sau"].astype("string").fillna("(trống)")
    khac = truoc != sau
    st.markdown(f"**{so(int(khac.sum()))}** ô của cột `{cot}` đã đổi.")
    if khac.any():
        st.dataframe(pd.DataFrame({"Trước": truoc[khac], "Sau": sau[khac]}).value_counts().rename("Số ô")
                     .reset_index().head(200), hide_index=True, width="stretch", height=320)

    st.subheader("Vụ bị bỏ")
    bi_bo = tho[[k not in k_sach for k in zip(tho["nguon"].astype(str), tho["dong_goc"].astype(str))]]
    st.dataframe(bi_bo[[c for c in KHOA + ["ngay", "gio", "tinh", "huyen", "dia_diem", "so_chet", "so_bi_thuong",
                                           "co_trung_khoa"] if c in bi_bo]],
                 hide_index=True, width="stretch")
    st.caption("Vụ trùng: cùng ngày, giờ, tỉnh, huyện, địa điểm, số chết và bị thương. Giữ bản có nhiều ô có giá trị hơn.")

    if mr is not None:
        st.subheader("Ô trống sau tiền xử lý (bảng mở rộng 2020–2021)")
        cot_mr = ["thoi_tiet", "mat_do_gt", "dang_duong", "loai_mat_duong", "nut_gt", "bien_bao", "den_chieu_sang",
                  "nguyen_nhan", "so_bi_can", "bo_tron"]
        o = pd.DataFrame([{"Cột": c, "Còn trống": mr[c].isna().mean(),
                           f"\"{KHONG_RO}\"": (mr[c].astype("string") == KHONG_RO).mean()} for c in cot_mr if c in mr])
        st.dataframe(o, hide_index=True, width="stretch",
                     column_config={"Còn trống": st.column_config.NumberColumn(format="percent"),
                                    f"\"{KHONG_RO}\"": st.column_config.NumberColumn(format="percent")})
        st.caption("\"Không rõ\" là nhãn riêng cho ô do đơn vị không nhập, không gộp với giá trị nào khác. "
                   "Số bị can trống được coi là không có (0); bỏ trốn trống là \"Không bỏ trốn\".")

with tab_ten:
    if td is None:
        st.info("Chưa có bảng ten_duong_chuan: chạy `tuyen_duong.py`.")
    else:
        nhom = (td.dropna(subset=["ten_chuan"]).groupby("ten_chuan")["ten_goc"]
                .agg(so_cach_viet="size", vi_du=lambda s: " | ".join(s.astype(str).head(6)))
                .sort_values("so_cach_viet", ascending=False).reset_index())
        tim = st.text_input("Tìm tên chuẩn", placeholder="vd ql1a, dt741")
        if tim:
            nhom = nhom[nhom["ten_chuan"].str.contains(tim.strip().lower(), regex=False)]
        st.dataframe(nhom, hide_index=True, width="stretch", height=420,
                     column_config={"ten_chuan": "Tên chuẩn", "so_cach_viet": "Số cách viết", "vi_du": "Ví dụ cách viết"})
        bo_ten = int(td["ten_chuan"].isna().sum())
        st.caption(f"{so(bo_ten)} cách viết chỉ ghi chung chung (đường liên xã, liên thôn…) không chỉ ra tuyến nào "
                   "nên bị bỏ. Vụ trống tên đường được tìm tiếp trong cột km và địa điểm.")

with tab_co:
    co = [("co_trung_khoa", "Trùng theo khoá (thu thập)", sach), ("co_ngay_loi", "Ngày lỗi (thu thập)", sach),
          ("co_gio_loi", "Giờ sai định dạng (thu thập)", sach), ("co_lech_thuong_vong", "Thương vong lệch phân loại (thu thập)", mr),
          ("gio_da_sua", "Giờ đã sửa", sach), ("co_gio_mac_dinh", "Giờ 00:00:00 nghi mặc định", sach),
          ("thang_khong_tron", "Tháng không trọn (đầu, cuối kỳ)", sach),
          ("thiet_hai_ngoai_lai", "Thiệt hại vô lý → trống", mr), ("so_bi_can_ngoai_lai", "Số bị can vô lý → trống", mr)]
    st.dataframe(pd.DataFrame([{"Cờ": c, "Ý nghĩa": y, "Số dòng": dem(df, c)} for c, y, df in co if df is not None and c in df]),
                 hide_index=True, width="stretch")
    st.caption("Cờ không bị xoá sau khi xử lý: mọi ô đã sửa đều truy được về dòng gốc qua khoá nguon + dong_goc.")

with tab_bc:
    for ten, tieu_de in [("kiem_tra_tien_xu_ly.txt", "Báo cáo làm sạch"), ("kiem_tra_tuyen_duong.txt", "Báo cáo tên tuyến")]:
        nd = doc_txt(ten)
        with st.expander(f"{tieu_de} ({ten})"):
            if nd:
                st.code(nd, language=None)
            else:
                st.caption(f"Chưa có {ten}")
