"""Triển khai: gán nhãn mức nguy hiểm cho tuyến đường bằng mô hình K-Means đã lưu.

Mô hình do mo_hinh_tuyen.py huấn luyện và lưu vào mo_hinh_k_means.joblib (cùng thư mục). File gồm:
mô hình K-Means (k = 3) trên log(1 + nạn nhân/tháng), thứ tự cụm -> nhãn, hai ngưỡng, số vụ tối thiểu,
tỉ lệ mỗi nhãn lúc huấn luyện (để theo dõi) và phiên bản scikit-learn.

Dùng trong code:
    from gan_nhan import gan_nhan
    gan_nhan(so_chet=20, so_bi_thuong=40, so_thang=12, so_vu=30)          # -> "Nguy hiểm"

Theo dõi (theo_doi): so tỉ lệ mỗi nhãn và hai ngưỡng khi huấn luyện lại trên dữ liệu mới với lúc huấn luyện.
Lệch nhiều -> phân bố đã đổi, nên chạy lại tuyen_duong.py và mo_hinh_tuyen.py trên toàn bộ dữ liệu.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FILE_MO_HINH = Path(__file__).resolve().parent / "mo_hinh_k_means.joblib"
CHUA_DU = "Chưa đủ dữ liệu"
LECH_TI_LE = 0.10      # cảnh báo khi tỉ lệ một nhãn lệch quá 10 điểm phần trăm
LECH_NGUONG = 0.25     # cảnh báo khi ngưỡng huấn luyện lại lệch quá 25%
TOI_THIEU_HUAN_LUYEN_LAI = 30


def tai_mo_hinh(duong_dan: Path = FILE_MO_HINH) -> dict:
    if not Path(duong_dan).exists():
        raise FileNotFoundError(f"Chưa có {Path(duong_dan).name}. Chạy mo_hinh_tuyen.py trước.")
    return joblib.load(duong_dan)


def toi_thieu_vu(so_thang, mo_hinh: dict) -> int:
    """Số vụ tối thiểu tỉ lệ theo độ dài kỳ: 10 vụ / 32 tháng lúc huấn luyện -> 3 vụ cho 8 tháng.
    Giữ nguyên 10 vụ cho kỳ ngắn sẽ chỉ chọn tuyến rất nhiều vụ, làm lệch tỉ lệ nhãn."""
    return max(1, math.ceil(mo_hinh["toi_thieu_vu"] * so_thang / mo_hinh["so_thang"]))


def gan_nhan_mang(nan_nhan_thang, mo_hinh: dict | None = None) -> np.ndarray:
    """Nhãn cho từng giá trị nạn nhân/tháng (không xét số vụ tối thiểu)."""
    m = tai_mo_hinh() if mo_hinh is None else mo_hinh
    x = np.log1p(np.clip(np.asarray(nan_nhan_thang, dtype=float), 0, None)).reshape(-1, 1)
    return np.asarray(m["nhan"], dtype=object)[m["thu_tu"][m["mo_hinh"].predict(x)]]


def gan_nhan(so_chet: float, so_bi_thuong: float, so_thang: float, so_vu: int,
             mo_hinh: dict | None = None) -> str:
    """Nhãn của một tuyến. Ít vụ hơn mức tối thiểu (10 vụ cho 32 tháng, tỉ lệ theo số tháng) -> "Chưa đủ dữ liệu"."""
    m = tai_mo_hinh() if mo_hinh is None else mo_hinh
    if so_thang <= 0:
        raise ValueError("so_thang phải lớn hơn 0")
    if so_vu < toi_thieu_vu(so_thang, m):
        return CHUA_DU
    return str(gan_nhan_mang([(so_chet + so_bi_thuong) / so_thang], m)[0])


def gan_nhan_bang(df: pd.DataFrame, mo_hinh: dict | None = None) -> pd.DataFrame:
    """Thêm cột nan_nhan_thang và nhan cho bảng có so_vu, so_chet, so_bi_thuong, so_thang."""
    m = tai_mo_hinh() if mo_hinh is None else mo_hinh
    thieu = {"so_vu", "so_chet", "so_bi_thuong", "so_thang"} - set(df.columns)
    if thieu:
        raise ValueError(f"Thiếu cột: {', '.join(sorted(thieu))}")
    d = df.copy()
    d["nan_nhan_thang"] = (d["so_chet"] + d["so_bi_thuong"]) / d["so_thang"]
    du = d["so_vu"] >= d["so_thang"].map(lambda t: toi_thieu_vu(t, m))
    d["nhan"] = np.where(du, gan_nhan_mang(d["nan_nhan_thang"], m), CHUA_DU)
    return d


def theo_doi(df: pd.DataFrame, mo_hinh: dict | None = None) -> pd.DataFrame:
    """So dữ liệu mới với lúc huấn luyện: tỉ lệ mỗi nhãn và hai ngưỡng nếu huấn luyện lại."""
    m = tai_mo_hinh() if mo_hinh is None else mo_hinh
    d = gan_nhan_bang(df, m)
    d = d[d["nhan"] != CHUA_DU]
    rows = []
    ti_le = d["nhan"].value_counts(normalize=True).reindex(m["nhan"], fill_value=0)
    for n in m["nhan"]:
        cu, moi = float(m["ti_le_nhan"][n]), float(ti_le[n])
        rows.append({"chi_so": f"tỉ lệ {n}", "luc_huan_luyen": cu, "du_lieu_moi": moi,
                     "chenh": moi - cu, "canh_bao": abs(moi - cu) > LECH_TI_LE})
    if len(d) >= TOI_THIEU_HUAN_LUYEN_LAI:
        x = np.log1p(d["nan_nhan_thang"].to_numpy(float)).reshape(-1, 1)
        tam = np.sort(KMeans(3, n_init=50, random_state=42).fit(x).cluster_centers_.ravel())
        moi = np.expm1((tam[:-1] + tam[1:]) / 2)
        for i, ten in enumerate(["ngưỡng Ít NH / TB", "ngưỡng TB / NH"]):
            cu = float(m["nguong"][i])
            rows.append({"chi_so": ten, "luc_huan_luyen": cu, "du_lieu_moi": float(moi[i]),
                         "chenh": float(moi[i]) - cu, "canh_bao": abs(moi[i] / cu - 1) > LECH_NGUONG})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gán nhãn mức nguy hiểm cho tuyến đường")
    ap.add_argument("--file", help="CSV có cột so_vu, so_chet, so_bi_thuong, so_thang")
    ap.add_argument("--vu", type=int)
    ap.add_argument("--chet", type=float)
    ap.add_argument("--bi-thuong", type=float)
    ap.add_argument("--thang", type=float)
    a = ap.parse_args()
    m = tai_mo_hinh()
    print(f"Mô hình huấn luyện {m['ngay_huan_luyen']} trên {m['so_tuyen']} tuyến ({m['giai_doan']}); "
          f"ngưỡng {m['nguong'][0]:.2f} và {m['nguong'][1]:.2f} nạn nhân/tháng; "
          f"tối thiểu {m['toi_thieu_vu']} vụ cho {m['so_thang']:g} tháng (tỉ lệ theo số tháng).")
    if a.file:
        df = pd.read_csv(a.file)
        print(gan_nhan_bang(df, m).to_string(index=False))
        print("\nTheo dõi so với lúc huấn luyện:")
        print(theo_doi(df, m).to_string(index=False))
    elif None not in (a.vu, a.chet, a.bi_thuong, a.thang):
        print(gan_nhan(a.chet, a.bi_thuong, a.thang, a.vu, m))
    else:
        ap.error("cần --file hoặc đủ --vu --chet --bi-thuong --thang")


if __name__ == "__main__":
    main()
