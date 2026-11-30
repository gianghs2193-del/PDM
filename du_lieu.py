"""Hàm đọc dữ liệu dùng chung cho các trang của app TNGT (có cache)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "bai_tap_lon"))
import csdl  # noqa: E402

THU_MUC = Path(__file__).resolve().parent / "bai_tap_lon" / "1_thu_thap_du_lieu"
NGUON = ["2020", "2021", "8T2022"]
COT_CO = ["co_trung_khoa", "co_ngay_loi", "co_gio_loi", "co_lech_thuong_vong"]
THANG = 32  # số tháng dữ liệu: 15/12/2019 – 14/08/2022
TIEN_TO = {"ql": "QL", "dt": "ĐT", "dh": "ĐH"}


def so(x: float, chu_so: int = 0) -> str:
    """Số kiểu Việt Nam: 1.234,56."""
    return f"{x:,.{chu_so}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def ten_dep(ten: str) -> str:
    """ql1a -> QL1A, dt741 -> ĐT741; tên phố (đã bỏ dấu) viết hoa chữ đầu."""
    ten = str(ten)
    if ten[:2] in TIEN_TO and ten[2:3].isdigit():
        return TIEN_TO[ten[:2]] + ten[2:].upper()
    return ten.title()


@st.cache_data(show_spinner="Đang đọc dữ liệu tích hợp...")
def doc_du_lieu() -> pd.DataFrame:
    df = csdl.doc("thu_thap", "du_lieu_tich_hop")
    df["gio_so"] = pd.to_numeric(df["gio"].str[:2], errors="coerce")
    df["thang"] = df["ngay"].dt.to_period("M").dt.to_timestamp()
    df["cap_duong"] = df["loai_duong"].str.split(" - ").str[0]  # bỏ hậu tố Nội thị / Nông thôn
    return df


@st.cache_data
def doc_tu_dien() -> pd.DataFrame:
    return csdl.doc("thu_thap", "tu_dien_du_lieu")


@st.cache_data
def doc_kiem_tra() -> str:
    return (THU_MUC / "kiem_tra.txt").read_text(encoding="utf-8")


@st.cache_data
def doc_file(ten: str) -> bytes:
    return (THU_MUC / ten).read_bytes()


@st.cache_data
def csv_du_lieu() -> bytes:
    """Dữ liệu tích hợp lấy từ CSDL, xuất CSV UTF-8 có BOM để tải về / mở bằng Excel."""
    return csdl.doc("thu_thap", "du_lieu_tich_hop").to_csv(index=False).encode("utf-8-sig")


@st.cache_data
def ty_le_thieu() -> pd.DataFrame:
    """% ô trống của từng thuộc tính theo nguồn, chỉ tính trên nguồn có cột đó (giống bước 6.3)."""
    df, td = doc_du_lieu(), doc_tu_dien()
    dong = []
    for _, r in td.iterrows():
        co = [m.strip() for m in str(r["co_o_nguon"]).split(",") if m.strip() in NGUON]
        for m in co:
            dong.append({"ten_cot": r["ten_cot"], "nhom": r["nhom"], "nguon": m,
                         "thieu": round(df.loc[df["nguon"] == m, r["ten_cot"]].isna().mean() * 100, 1)})
    return pd.DataFrame(dong)
