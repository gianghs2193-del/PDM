"""Bước 4: mô hình K-Means xếp tuyến đường vào ba mức Ít nguy hiểm, Trung bình, Nguy hiểm.

Đơn vị: tuyến = tỉnh × tên đường đã chuẩn hoá (bước 3, bai_tap_lon/3_xu_ly_du_lieu/tuyen_duong.py).
Chỉ số nguy hiểm = số nạn nhân (chết + bị thương) mỗi tháng. Dữ liệu không có lưu lượng xe và chiều dài tuyến,
nên "nguy hiểm" = nhiều người bị nạn được ghi nhận, không phải nguy cơ trên mỗi lượt xe.

[K] CHỌN SỐ CỤM: K = 2..6 trên log(1 + nạn nhân/tháng): inertia (elbow), silhouette, Davies–Bouldin, cụm nhỏ nhất.
[A] GÁN NHÃN BẰNG PHÂN CỤM: tuyến có ≥ 10 vụ trong 15/12/2019 – 14/08/2022 (32 tháng).
    K-Means (k = 3, k-means++, n_init = 50, random_state = 42) trên một chiều là log(1 + nạn nhân/tháng);
    dữ liệu một chiều nên kiểm tra được inertia so với lời giải tối ưu chính xác (thử mọi cặp điểm cắt);
    cụm xếp theo tâm: Ít nguy hiểm < Trung bình < Nguy hiểm; ngưỡng = điểm giữa hai tâm, đổi về thang gốc.
    Gọi "Ít nguy hiểm" thay vì "An toàn": mọi tuyến được xét đều có ≥ 10 vụ.
    Kèm nhãn của cách chia 3 nhóm bằng nhau (nhan_chia_deu) để so ở [E].
[A2] HỒ SƠ TỪNG CỤM: số tuyến, số vụ, chết, bị thương (Kruskal–Wallis), tuyến nhóm Nguy hiểm,
    nhóm của mỗi tuyến qua từng năm (cùng ngưỡng của cả giai đoạn) và số tuyến chuyển nhóm.
[E] ĐÁNH GIÁ: so K-Means với AHC (Ward, average), GMM và chia 3 nhóm đều trên cùng tuyến, cùng đặc trưng:
    cỡ cụm, silhouette, Davies–Bouldin, Calinski–Harabasz, ARI so với K-Means, độ bền 2020 -> 2021
    (gán nhãn riêng năm báo cáo 2020 và 2021 rồi so: tỉ lệ giữ nguyên nhãn, kappa có trọng số);
    đánh giá theo nghiệp vụ: phần người chết nhóm Nguy hiểm nắm giữ, số năm mỗi tuyến nguy hiểm giữ nhãn.
[F] LƯU MÔ HÌNH: mo_hinh_k_means.joblib (mô hình, thứ tự nhãn, ngưỡng, tỉ lệ nhãn lúc huấn luyện);
    nạp lại bằng gan_nhan.py, gán lại toàn bộ tuyến và kiểm tra khớp 100%.

Đầu vào  : tien_xu_ly.tuyen_nam
Đầu ra   : schema mo_hinh_tuyen: chon_k, nhan_tuyen, ho_so_cum, chuyen_nhom, nhan_theo_nam, danh_gia_mo_hinh (+ .csv);
           mo_hinh_k_means.joblib (dùng qua gan_nhan.py);
           kiem_tra_mo_hinh_tuyen.txt (cũng in ra màn hình)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, cohen_kappa_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture

GOC = Path(__file__).resolve().parent
sys.path.insert(0, str(GOC.parent))
sys.path.insert(0, str(GOC.parent / "3_xu_ly_du_lieu"))
import csdl  # noqa: E402
from tuyen_duong import SO_THANG  # noqa: E402
from gan_nhan import FILE_MO_HINH, gan_nhan_mang, tai_mo_hinh  # noqa: E402

SC = "mo_hinh_tuyen"
NHAN = ["Ít nguy hiểm", "Trung bình", "Nguy hiểm"]
TOI_THIEU_HIEN_TAI = 10     # tuyến ≥ 10 vụ trong cả giai đoạn
N_INIT = 50                 # số lần khởi tạo K-Means: 10 lần chưa chắc đạt tối ưu toàn cục
TOI_THIEU_MAU = 5           # độ bền theo năm: tuyến ≥ 5 vụ trong năm 2020 hoặc 2021
THANG = sum(SO_THANG.values())   # 32 tháng
BC: list[str] = ["BÁO CÁO MÔ HÌNH K-MEANS: TUYẾN ĐƯỜNG NGUY HIỂM / TRUNG BÌNH / ÍT NGUY HIỂM", "=" * 70]


def p(dong: str = "") -> None:
    print(dong, flush=True)
    BC.append(dong)


def chia_3(v) -> np.ndarray:
    """0/1/2 theo tam phân vị (giá trị bằng ngưỡng xếp vào nhóm thấp hơn), dùng làm cách chia đối chứng."""
    v = np.asarray(v, dtype=float)
    return np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]), right=True)


def nhan_km(km: KMeans) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Từ K-Means (k = 3) đã học trên log(1 + nạn nhân/tháng): nhãn 0/1/2 đánh số theo tâm tăng dần,
    hai ngưỡng (điểm giữa hai tâm liền kề, đổi về thang gốc) và bảng đổi số cụm -> số nhãn."""
    doi = np.empty(3, int)
    doi[np.argsort(km.cluster_centers_.ravel())] = np.arange(3)
    tam = np.sort(km.cluster_centers_.ravel())
    return doi[km.labels_], np.expm1((tam[:-1] + tam[1:]) / 2), doi


def loai_tuyen(ten: pd.Series) -> pd.Series:
    return ten.str.extract(r"^(ql|dt|dh|cao toc|duong ho chi minh)")[0].map(
        {"ql": "Quốc lộ", "dt": "Đường tỉnh", "dh": "Đường huyện", "cao toc": "Cao tốc",
         "duong ho chi minh": "Đường Hồ Chí Minh"}).fillna("Đường phố / khác")


# ---------------------------------------------------------------- [A] GÁN NHÃN BẰNG PHÂN CỤM

def nhan_hien_tai() -> None:
    t = csdl.doc("tien_xu_ly", "tuyen_nam")
    a = t.groupby(["tinh", "ten_chuan"]).agg(vung=("vung", "first"), so_vu=("so_vu", "sum"),
                                              so_chet=("so_chet", "sum"), so_bi_thuong=("so_bi_thuong", "sum"),
                                              so_vu_co_chet=("so_vu_co_chet", "sum")).reset_index()
    a = a[a["so_vu"] >= TOI_THIEU_HIEN_TAI].copy()
    a["loai_tuyen"] = loai_tuyen(a["ten_chuan"])
    a["nan_nhan_thang"] = (a["so_chet"] + a["so_bi_thuong"]) / THANG
    a["ti_le_co_chet"] = a["so_vu_co_chet"] / a["so_vu"]
    v = a["nan_nhan_thang"].to_numpy()
    mo_hinh = chon_k(v)
    p(f"\n[A] GÁN NHÃN BẰNG PHÂN CỤM: tuyến ≥ {TOI_THIEU_HIEN_TAI} vụ, 15/12/2019 – 14/08/2022 ({THANG:g} tháng)")
    km, nguong_km, doi = nhan_km(mo_hinh)
    td = chia_3(v)
    nguong_td = np.quantile(v, [1 / 3, 2 / 3])
    p(f"    {len(a)} tuyến, {a['so_vu'].sum():,d} vụ, {a['tinh'].nunique()} tỉnh")
    p(f"    {'cách gán nhãn':28s} {'Ít NH':>8s} {'TB':>5s} {'NH':>5s}   ngưỡng (nạn nhân/tháng)")
    for ten, nh, ng in [("K-Means, log nạn nhân/tháng", km, nguong_km), ("Chia 3 nhóm bằng nhau", td, nguong_td)]:
        b = np.bincount(nh, minlength=3)
        p(f"    {ten:28s} {b[0]:8d} {b[1]:5d} {b[2]:5d}   Ít nguy hiểm ≤ {ng[0]:.2f} < Trung bình ≤ {ng[1]:.2f} < Nguy hiểm")

    a["nhan"] = [NHAN[i] for i in km]
    a["nhan_chia_deu"] = [NHAN[i] for i in td]
    a = a.sort_values("nan_nhan_thang", ascending=False).reset_index(drop=True)
    a["hang"] = np.arange(1, len(a) + 1)
    p("    Theo loại tuyến (số tuyến nguy hiểm / tổng):")
    for lt, g in a.groupby("loai_tuyen"):
        p(f"      {lt:20s} {int((g['nhan'] == 'Nguy hiểm').sum()):3d} / {len(g):3d}")
    p("    10 tuyến nguy hiểm nhất:")
    for _, r in a.head(10).iterrows():
        p(f"      {r['hang']:2d}. {r['tinh'] + ' | ' + r['ten_chuan']:30s} {r['so_vu']:4d} vụ, {r['so_chet']:3d} chết,"
          f" {r['so_bi_thuong']:3d} bị thương -> {r['nan_nhan_thang']:5.2f} nạn nhân/tháng")
    cot = ["hang", "tinh", "ten_chuan", "loai_tuyen", "vung", "so_vu", "so_chet", "so_bi_thuong",
           "nan_nhan_thang", "ti_le_co_chet", "nhan", "nhan_chia_deu"]
    a[cot].to_csv(GOC / "nhan_tuyen.csv", index=False, encoding="utf-8-sig")
    csdl.ghi(a[cot], SC, "nhan_tuyen")
    ho_so_cum(a, nguong_km, t)
    danh_gia(a, nguong_km, t)
    luu_mo_hinh(a, nguong_km, mo_hinh, doi)


# ---------------------------------------------------------------- [A2] HỒ SƠ TỪNG CỤM

def ho_so_cum(a: pd.DataFrame, nguong: np.ndarray, t: pd.DataFrame) -> None:
    """Mô tả ba cụm: số tuyến, số vụ, chết, bị thương; tuyến nhóm cao; nhóm của mỗi tuyến thay đổi qua từng năm."""
    from scipy.stats import kruskal
    p(f"\n[A2] HỒ SƠ TỪNG CỤM ({len(a)} tuyến, 15/12/2019 – 14/08/2022)")
    rows = []
    for n in NHAN:
        g = a[a["nhan"] == n]
        rows.append({"nhan": n, "so_tuyen": len(g), "ti_le_tuyen": len(g) / len(a),
                     "vu_tb": g["so_vu"].mean(), "vu_thang_tb": g["so_vu"].mean() / THANG,
                     "chet_tb": g["so_chet"].mean(), "bi_thuong_tb": g["so_bi_thuong"].mean(),
                     "nan_nhan_thang_tb": g["nan_nhan_thang"].mean(), "ti_le_vu_co_chet": g["ti_le_co_chet"].mean(),
                     "tong_vu": int(g["so_vu"].sum()), "tong_chet": int(g["so_chet"].sum()),
                     "tong_bi_thuong": int(g["so_bi_thuong"].sum()),
                     "ti_le_chet": g["so_chet"].sum() / a["so_chet"].sum(),
                     "ti_le_bi_thuong": g["so_bi_thuong"].sum() / a["so_bi_thuong"].sum()})
    hs = pd.DataFrame(rows)
    p(f"    {'cụm':13s} {'tuyến':>6s} {'vụ TB':>7s} {'chết TB':>8s} {'BT TB':>7s} {'NN/tháng':>9s} {'% vụ có chết':>13s}"
      f" {'tổng chết':>10s} {'tổng BT':>8s}")
    for r in hs.itertuples():
        p(f"    {r.nhan:13s} {r.so_tuyen:6d} {r.vu_tb:7.1f} {r.chet_tb:8.1f} {r.bi_thuong_tb:7.1f} {r.nan_nhan_thang_tb:9.2f}"
          f" {r.ti_le_vu_co_chet:12.0%} {r.tong_chet:6d} ({r.ti_le_chet:3.0%}) {r.tong_bi_thuong:5d} ({r.ti_le_bi_thuong:3.0%})")
    for cot, ten in [("so_vu", "số vụ"), ("so_chet", "số chết"), ("so_bi_thuong", "số bị thương")]:
        kq = kruskal(*[a.loc[a["nhan"] == n, cot] for n in NHAN])
        p(f"    Kruskal–Wallis {ten:13s}: H = {kq.statistic:6.1f}, p = {kq.pvalue:.1e} (ba cụm khác nhau nếu p < 0,05)")
    nh = a[a["nhan"] == "Nguy hiểm"]
    p(f"    Nhóm Nguy hiểm: {len(nh)} tuyến ở {nh['tinh'].nunique()} tỉnh; theo loại tuyến: "
      + ", ".join(f"{k} {v}" for k, v in nh["loai_tuyen"].value_counts().items()))

    # nhóm theo từng năm: dùng cùng ngưỡng của cả giai đoạn để so được giữa các năm
    w = t.pivot_table(index=["tinh", "ten_chuan"], columns="nam", values="nan_nhan_thang", fill_value=0)
    w = w.reindex(pd.MultiIndex.from_frame(a[["tinh", "ten_chuan"]]), fill_value=0)
    nam = sorted(w.columns)
    nhan_nam = pd.DataFrame({y: np.digitize(w[y].to_numpy(), nguong, right=True) for y in nam}, index=w.index)
    p(f"    Nhóm theo từng năm (cùng ngưỡng {nguong[0]:.2f} / {nguong[1]:.2f} nạn nhân/tháng):")
    p(f"      {'năm':6s} " + " ".join(f"{n:>13s}" for n in NHAN))
    for y in nam:
        b = np.bincount(nhan_nam[y], minlength=3)
        p(f"      {y:<6d} " + " ".join(f"{v:13d}" for v in b))
    chuyen = []
    for y0, y1 in zip(nam[:-1], nam[1:]):
        cm = pd.crosstab(nhan_nam[y0], nhan_nam[y1]).reindex(index=range(3), columns=range(3), fill_value=0)
        giu = np.trace(cm.to_numpy()) / cm.to_numpy().sum()
        p(f"      {y0} -> {y1}: giữ nhóm {giu:.0%}, lên nhóm {np.triu(cm.to_numpy(), 1).sum()},"
          f" xuống nhóm {np.tril(cm.to_numpy(), -1).sum()} tuyến")
        for i in range(3):
            for j in range(3):
                chuyen.append({"tu_nam": y0, "den_nam": y1, "tu": NHAN[i], "den": NHAN[j], "so_tuyen": int(cm.iat[i, j])})
    lien = (nhan_nam == 2).all(axis=1)
    p(f"      Nguy hiểm cả {len(nam)} năm: {int(lien.sum())} tuyến")
    nn = nhan_nam.reset_index().melt(id_vars=["tinh", "ten_chuan"], var_name="nam", value_name="ma")
    nn["nhan_nam"] = [NHAN[i] for i in nn["ma"]]
    nn = nn.merge(w.reset_index().melt(id_vars=["tinh", "ten_chuan"], var_name="nam", value_name="nan_nhan_thang"),
                  on=["tinh", "ten_chuan", "nam"]).drop(columns="ma")
    for ten, df in [("ho_so_cum", hs), ("chuyen_nhom", pd.DataFrame(chuyen)), ("nhan_theo_nam", nn)]:
        df.to_csv(GOC / f"{ten}.csv", index=False, encoding="utf-8-sig")
        csdl.ghi(df, SC, ten)


# ---------------------------------------------------------------- [K] CHỌN SỐ CỤM

def inertia_toi_uu_3(x: np.ndarray) -> float:
    """Inertia nhỏ nhất có thể khi chia dữ liệu một chiều thành 3 cụm: thử mọi cặp điểm cắt trên dãy đã sắp xếp."""
    s = np.sort(np.asarray(x, dtype=float).ravel())
    n = len(s)
    c1, c2 = np.concatenate([[0], np.cumsum(s)]), np.concatenate([[0], np.cumsum(s ** 2)])

    def sse(i, j):
        return c2[j] - c2[i] - (c1[j] - c1[i]) ** 2 / (j - i)

    i, j = np.triu_indices(n, 1)
    ok = (i >= 1) & (j <= n - 1)
    i, j = i[ok], j[ok]
    return float((sse(0, i) + sse(i, j) + sse(j, n)).min())


def chon_k(v: np.ndarray) -> KMeans:
    """Chạy K-Means với K = 2..6 trên cùng đặc trưng để chọn số cụm; trả về mô hình K = 3."""
    x = np.log1p(np.clip(v, 0, None)).reshape(-1, 1)
    p(f"\n[K] CHỌN SỐ CỤM ({len(x)} tuyến, đặc trưng log(1 + nạn nhân/tháng))")
    p(f"    {'K':>3s} {'inertia':>9s} {'silhouette':>11s} {'Davies–Bouldin':>15s} {'cụm nhỏ nhất':>13s}")
    rows, mh = [], {}
    for k in range(2, 7):
        km = mh[k] = KMeans(k, n_init=N_INIT, random_state=42).fit(x)
        r = {"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(x, km.labels_),
             "davies_bouldin": davies_bouldin_score(x, km.labels_), "cum_nho_nhat": int(np.bincount(km.labels_).min())}
        rows.append(r)
        p(f"    {k:3d} {r['inertia']:9.2f} {r['silhouette']:11.3f} {r['davies_bouldin']:15.3f} {r['cum_nho_nhat']:13d}")
    km = mh[3]
    tam = np.sort(km.cluster_centers_.ravel())
    p(f"    K = 3: hội tụ sau {km.n_iter_} vòng; tâm (log) {', '.join(f'{c:.2f}' for c in tam)}"
      f" = {', '.join(f'{c:.2f}' for c in np.expm1(tam))} nạn nhân/tháng")
    toi_uu = inertia_toi_uu_3(x)
    lech = km.inertia_ / toi_uu - 1
    p(f"    Inertia K-Means {km.inertia_:.4f}, tối ưu chính xác {toi_uu:.4f} (lệch {lech:.4%},"
      f" {N_INIT} lần khởi tạo)" + ("" if lech < 1e-6 else "  <-- chưa đạt tối ưu, tăng N_INIT"))
    df = pd.DataFrame(rows)
    df.to_csv(GOC / "chon_k.csv", index=False, encoding="utf-8-sig")
    csdl.ghi(df, SC, "chon_k")
    return km


# ---------------------------------------------------------------- [E] ĐÁNH GIÁ

MO_HINH = {
    "K-Means": lambda x: KMeans(3, n_init=N_INIT, random_state=42).fit_predict(x),
    "AHC Ward": lambda x: AgglomerativeClustering(3, linkage="ward").fit_predict(x),
    "AHC average": lambda x: AgglomerativeClustering(3, linkage="average").fit_predict(x),
    "GMM": lambda x: GaussianMixture(3, n_init=5, random_state=42).fit(x).predict(x),
    "Chia 3 nhóm đều": lambda x: chia_3(x.ravel()),
}


def thu_tu(nhan: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Đánh số lại cụm 0/1/2 theo trung bình x tăng dần, để nhãn các mô hình so được với nhau."""
    tb = pd.Series(x.ravel()).groupby(np.asarray(nhan)).mean().sort_values()
    doi = {c: i for i, c in enumerate(tb.index)}
    return np.array([doi[c] for c in nhan])


def danh_gia(a: pd.DataFrame, nguong: np.ndarray, t: pd.DataFrame) -> None:
    p(f"\n[E] ĐÁNH GIÁ: K-MEANS SO VỚI CÁC MÔ HÌNH PHÂN CỤM KHÁC ({len(a)} tuyến, cùng đặc trưng log(1 + nạn nhân/tháng))")
    x = np.log1p(a["nan_nhan_thang"].to_numpy(float)).reshape(-1, 1)
    nn_nam = t.pivot_table(index=["tinh", "ten_chuan"], columns="nam", values="nan_nhan_thang", fill_value=0)
    vu = t.pivot_table(index=["tinh", "ten_chuan"], columns="nam", values="so_vu", fill_value=0)
    w = nn_nam[(vu[2020] >= TOI_THIEU_MAU) | (vu[2021] >= TOI_THIEU_MAU)]
    x20, x21 = (np.log1p(w[y].to_numpy(float)).reshape(-1, 1) for y in (2020, 2021))
    km = a["nhan"].to_numpy()   # nhãn K-Means đã gán ở [A], dùng làm mốc ARI
    p(f"    {'mô hình':16s} {'cỡ 3 cụm':>13s} {'silhouette':>10s} {'DBI':>5s} {'CH':>6s} {'ARI/KM':>6s}"
      f" {'giữ nhãn':>8s} {'kappa':>5s}   (độ bền: {len(w)} tuyến, gán riêng 2020 và 2021)")
    rows = []
    for ten, f in MO_HINH.items():
        nh, n20, n21 = thu_tu(f(x), x), thu_tu(f(x20), x20), thu_tu(f(x21), x21)
        c = np.bincount(nh, minlength=3)
        r = {"mo_hinh": ten, "it_nguy_hiem": int(c[0]), "trung_binh": int(c[1]), "nguy_hiem": int(c[2]),
             "silhouette": silhouette_score(x, nh), "davies_bouldin": davies_bouldin_score(x, nh),
             "calinski_harabasz": calinski_harabasz_score(x, nh), "ari_k_means": adjusted_rand_score(km, nh),
             "giu_nguyen_nhan": float(np.mean(n20 == n21)),
             "kappa_2020_2021": cohen_kappa_score(n20, n21, weights="linear")}
        rows.append(r)
        p(f"    {ten:16s} {f'{c[0]}/{c[1]}/{c[2]}':>13s} {r['silhouette']:10.3f} {r['davies_bouldin']:5.3f}"
          f" {r['calinski_harabasz']:6.0f} {r['ari_k_means']:6.2f} {r['giu_nguyen_nhan']:8.0%} {r['kappa_2020_2021']:5.2f}")
    p("    -> Chất lượng cụm: K-Means, AHC Ward, GMM gần như ngang nhau (K-Means có CH cao nhất).")
    p("       GMM bền theo thời gian hơn K-Means; AHC average bền nhưng dồn gần hết tuyến vào một cụm.")
    p("       Giữ K-Means: CH cao nhất, ranh giới cứng dễ giải thích (một ngưỡng nạn nhân/tháng), đúng phạm vi bài.")

    p("  Đánh giá theo mục tiêu (tìm tuyến cần ưu tiên):")
    nh = a[a["nhan"] == "Nguy hiểm"]
    p(f"    Nhóm Nguy hiểm: {len(nh)} / {len(a)} tuyến ({len(nh) / len(a):.0%}) nắm {nh['so_chet'].sum() / a['so_chet'].sum():.0%}"
      f" số người chết và {(nh['so_chet'] + nh['so_bi_thuong']).sum() / (a['so_chet'] + a['so_bi_thuong']).sum():.0%}"
      " số nạn nhân của các tuyến được gán nhãn")
    wn = nn_nam.reindex(pd.MultiIndex.from_frame(nh[["tinh", "ten_chuan"]]), fill_value=0)
    so_nam = sum((np.digitize(wn[y].to_numpy(), nguong, right=True) == 2).astype(int) for y in sorted(wn.columns))
    p(f"    Tuyến Nguy hiểm giữ nhãn Nguy hiểm: cả {wn.shape[1]} năm {int((so_nam == wn.shape[1]).sum())},"
      f" ít nhất 2 năm {int((so_nam >= 2).sum())}, chỉ 1 năm hoặc không năm nào {int((so_nam <= 1).sum())}")
    it = a[a["nhan"] == "Ít nguy hiểm"]
    p(f"    Giới hạn: {int((it['so_chet'] >= 10).sum())} tuyến Ít nguy hiểm vẫn có từ 10 người chết"
      f" (nhiều nhất {int(it['so_chet'].max())}): nhãn đo tổng nạn nhân mỗi tháng, không riêng số chết")
    df = pd.DataFrame(rows)
    df.to_csv(GOC / "danh_gia_mo_hinh.csv", index=False, encoding="utf-8-sig")
    csdl.ghi(df, SC, "danh_gia_mo_hinh")


# ---------------------------------------------------------------- [F] LƯU MÔ HÌNH

def luu_mo_hinh(a: pd.DataFrame, nguong: np.ndarray, km: KMeans, doi: np.ndarray) -> None:
    p("\n[F] LƯU MÔ HÌNH ĐỂ TRIỂN KHAI")
    v = a["nan_nhan_thang"].to_numpy(float)
    goi = {"mo_hinh": km, "thu_tu": doi, "nhan": NHAN, "dac_trung": "log(1 + nạn nhân/tháng)",
           "tam_nan_nhan_thang": np.expm1(np.sort(km.cluster_centers_.ravel())), "nguong": np.asarray(nguong),
           "toi_thieu_vu": TOI_THIEU_HIEN_TAI, "giai_doan": "15/12/2019 – 14/08/2022",
           "so_thang": float(THANG), "so_tuyen": len(a),
           "ti_le_nhan": a["nhan"].value_counts(normalize=True).reindex(NHAN, fill_value=0).to_dict(),
           "sklearn": sklearn.__version__, "ngay_huan_luyen": time.strftime("%Y-%m-%d")}
    joblib.dump(goi, FILE_MO_HINH)
    khop = np.mean(gan_nhan_mang(v, tai_mo_hinh()) == a["nhan"].to_numpy())
    p(f"    Đã lưu {FILE_MO_HINH.name}: ngưỡng {nguong[0]:.2f} và {nguong[1]:.2f} nạn nhân/tháng,"
      f" scikit-learn {sklearn.__version__}")
    p(f"    Nạp lại và gán nhãn {len(a)} tuyến: khớp {khop:.0%} với nhãn vừa gán")
    if khop < 1:
        raise RuntimeError("Mô hình nạp lại cho nhãn khác lúc huấn luyện")


def main() -> None:
    nhan_hien_tai()
    p(f"\n    {SC}: chon_k, nhan_tuyen, ho_so_cum, chuyen_nhom, nhan_theo_nam, danh_gia_mo_hinh")
    (GOC / "kiem_tra_mo_hinh_tuyen.txt").write_text("\n".join(BC), encoding="utf-8")
    print("    Đã lưu kiem_tra_mo_hinh_tuyen.txt")


if __name__ == "__main__":
    bat_dau = time.perf_counter()
    try:
        main()
        print(f"KẾT THÚC: XONG sau {time.perf_counter() - bat_dau:.1f} giây")
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"KẾT THÚC: LỖI sau {time.perf_counter() - bat_dau:.1f} giây")
        sys.exit(1)
