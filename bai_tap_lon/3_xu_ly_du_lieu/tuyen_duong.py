"""Bước 3, xử lý dữ liệu: tạo bảng tuyến đường theo năm.

Mục đích: xác định tuyến đường nào nguy hiểm, trung bình, ít nguy hiểm. Đơn vị phân tích đổi từ
một vụ sang một tuyến, nên bước này:
    [1] chuẩn hoá tên đường (ten_duong): bỏ dấu, chữ thường, gộp các cách viết của cùng một tuyến
        (vd "Quốc lộ 1A", "Quoc lo 1A", "QL1", "QLI" -> ql1a; "ĐT 741", "DT741", "Tỉnh lộ 741" -> dt741);
        tên chung chung không chỉ ra một tuyến cụ thể (liên xã, liên thôn, tỉnh lộ không số…) bị bỏ;
        nếu cột tên đường trống hoặc chung chung, tìm tên tuyến trong cột km rồi cột địa điểm
        (nhiều file ghi "Km 110+20, QL1A, …" vào đó): trước hết số tuyến (QL…, ĐT/TL…, ĐH…),
        sau đó tên đường phố có chữ "đường / phố / đại lộ" đứng đầu đoạn địa điểm đầu tiên;
    [2] tuyến = tỉnh × tên đã chuẩn hoá (cùng quốc lộ qua hai tỉnh là hai tuyến: mỗi tỉnh quản lý đoạn của mình);
    [3] gộp các vụ thành bảng tuyến × năm: số vụ, số người chết, số người bị thương, số nạn nhân,
        số nạn nhân mỗi tháng (chỉ số nguy hiểm), tỉ lệ vụ có người chết, tỉ lệ vụ ban đêm, cuối tuần, cấp đường, vùng.
Năm = năm báo cáo của nguồn (15/12 năm trước – 14/12), không phải năm dương lịch: 2020 và 2021 mỗi năm 12 tháng,
2022 có 8 tháng (15/12/2021 – 14/08/2022). Cả giai đoạn 15/12/2019 – 14/08/2022 tròn 32 tháng, không bỏ vụ nào.

Chỉ số nguy hiểm = (số người chết + số người bị thương) / số tháng có dữ liệu của năm đó.
Lưu ý: dữ liệu không có lưu lượng xe và chiều dài tuyến, nên "nguy hiểm" ở đây nghĩa là
"nhiều người bị nạn được ghi nhận", không phải nguy cơ trên mỗi lượt xe.

Đầu vào  : tien_xu_ly.tai_nan_loi_sach (bước 2, bai_tap_lon/2_tien_xu_ly)
Đầu ra   : tien_xu_ly.ten_duong_chuan (tên gốc -> tên chuẩn), tien_xu_ly.tuyen_nam (+ .csv);
           kiem_tra_tuyen_duong.txt (cũng in ra màn hình)
"""
from __future__ import annotations

import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parent
sys.path.insert(0, str(GOC.parent))
import csdl  # noqa: E402

TX = "tien_xu_ly"
BC: list[str] = ["BÁO CÁO TẠO BẢNG TUYẾN ĐƯỜNG THEO NĂM", "=" * 70]
SO_THANG = {2020: 12.0, 2021: 12.0, 2022: 8.0}   # năm báo cáo 15/12 – 14/12; 2022: 15/12/2021 – 14/08/2022
NAM_BAO_CAO = {"2020": 2020, "2021": 2021, "8T2022": 2022}   # nguồn -> năm báo cáo
KHUNG_DEM = {"19-22", "22-24", "00-04", "04-06"}

# tên chung chung: không chỉ ra một tuyến cụ thể -> bỏ
CHUNG_CHUNG = re.compile(
    r"^(duong )?(lien (xa|thon|huyen|xom|ap|khu|phuong|to)|be tong|dat|noi (bo|dong|thon)|thon|xom|ap|xa(?! lo)|"
    r"khong( ro)?|hem|ngo|kiet|ngach|nong thon|dan sinh|ra vao|lang|nhanh|tam|giao thong nong thon)\b|"
    r"^(duong )?(quoc lo|tinh lo|huyen lo|duong tinh|duong huyen|ql|dt|tl|dh)$")


def bo_dau(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def chuan_hoa(ten) -> str | None:
    """Tên đường gốc -> mã tuyến chuẩn, hoặc None nếu thiếu / không chỉ ra một tuyến cụ thể."""
    if not isinstance(ten, str) or not ten.strip():
        return None
    s = bo_dau(ten)
    s = re.sub(r"^duong (?=(quoc lo|ql|tinh lo|tl|dt|huyen lo|dh|cao toc|ho chi minh)\b)", "", s)
    if CHUNG_CHUNG.search(s):
        return None
    m = re.match(r"^(quoc lo|ql|q l)\s*([0-9]+[a-z]?|[ivx]+)\b", s)
    if m:
        so = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9",
              "x": "10"}.get(m.group(2), m.group(2))
        return "ql1a" if so == "1" else f"ql{so}"
    m = re.match(r"^(duong tinh|tinh lo|dt|tl)\s*([0-9]+[a-z]?)\b", s)
    if m:
        return f"dt{m.group(2)}"
    m = re.match(r"^(duong huyen|huyen lo|dh|hl)\s*([0-9]+[a-z]?)\b", s)
    if m:
        return f"dh{m.group(2)}"
    if re.match(r"^(duong )?ho chi minh\b", s):
        return "duong ho chi minh"
    if s.startswith("cao toc"):
        return s
    return re.sub(r"^duong ", "", s) or None   # đường phố: bỏ chữ "đường" ở đầu


SO_TUYEN = re.compile(r"\b(quoc lo|ql|q l|tinh lo|duong tinh|dt|tl|huyen lo|duong huyen|dh|hl)\s*([a-z]?[0-9]+[a-z]?)\b")


def tim_so_tuyen(chu) -> str | None:
    """Tìm số tuyến (QL / ĐT / ĐH) ở bất kỳ chỗ nào trong một đoạn chữ, vd "Km 110 + 20 , QL1A, Tân Văn 3"."""
    if not isinstance(chu, str):
        return None
    m = SO_TUYEN.search(bo_dau(chu))
    if not m:
        return None
    loai, so = m.groups()
    if loai in ("quoc lo", "ql", "q l"):
        return "ql1a" if so == "1" else f"ql{so}"
    return f"dt{so}" if loai in ("tinh lo", "duong tinh", "dt", "tl") else f"dh{so}"


def tim_duong_pho(dia_diem) -> str | None:
    """Đoạn đầu của địa điểm (trước dấu phẩy), bỏ số nhà / lý trình; chỉ nhận khi "Đường / Phố / Đại lộ" (có dấu,
    hoặc "Duong" không dấu) đứng đầu: tên không có tiền tố ("Hoàng Liệt", "Tân Uyên") thường là phường, xã,
    và "Phổ Ninh" (tên xã) sẽ thành "pho ninh" nếu bỏ dấu trước khi kiểm tra."""
    if not isinstance(dia_diem, str):
        return None
    o = unicodedata.normalize("NFC", re.split(r"[,(;]", dia_diem)[0]).lower().strip()
    o = re.sub(r"^(số nhà |số |so )?[0-9]+[a-z]?([/ -][0-9]+[a-z]?)* ", "", o)
    o = re.sub(r"^km ?[0-9]+( ?\+ ?[0-9]+ ?m?)? ", "", o).strip()
    if not re.match(r"^(tuyến )?(đường|phố|đại lộ|duong) ", o):
        return None
    s = bo_dau(re.sub(r"^tuyến ", "", o))
    if re.match(r"^duong (hcm|ho chi minh)\b", s):
        return "duong ho chi minh"
    if re.match(r"^(duong|pho) (nhua|dat|be tong|dan sinh|noi bo|mon|dan|nong thon|lien|giao thong|vao|gom|tranh)\b", s) \
            and not re.match(r"^duong (gom|tranh) [a-z]+ [a-z]", s):
        return None
    # cắt phần mô tả vị trí phía sau tên đường: "Đường Thống Nhất Khu 3", "… Ngang Cột Đèn …", "… Phường 3"
    s = re.split(r" (thuoc|truoc|ngang|khu pho|khu|kp|ap|thon|xom|to dan pho|so nha|nga ba|nga tu|gan|phuong|tt|"
                 r"tren cau|doi dien|khom|khu vuc|doan qua)( |$)", s)[0]
    ten = chuan_hoa(s)
    return ten if ten and ten not in ("duong", "pho") and re.search(r"[a-z]{2}", ten) else None


def gan_tuyen(d: pd.DataFrame) -> pd.DataFrame:
    """Mỗi vụ -> (ten_chuan, nguon_ten): lấy từ ten_duong; thiếu thì số tuyến trong km, rồi trong dia_diem;
    rồi tên đường phố ở đầu dia_diem. Không tìm được -> None."""
    ten = d["ten_duong"].map(chuan_hoa)
    nguon = pd.Series(np.where(ten.notna(), "ten_duong", None), index=d.index, dtype=object)
    for cot, ham in [("km", tim_so_tuyen), ("dia_diem", tim_so_tuyen), ("dia_diem", tim_duong_pho)]:
        thieu = ten.isna()
        moi = d.loc[thieu, cot].map(ham)
        ten.loc[moi.index] = moi
        nguon.loc[moi.dropna().index] = cot if ham is tim_so_tuyen else "dia_diem (tên phố)"
    return pd.DataFrame({"ten_chuan": ten, "nguon_ten": nguon}, index=d.index)


def p(dong: str = "") -> None:
    print(dong, flush=True)
    BC.append(dong)


def main() -> None:
    d = csdl.doc(TX, "tai_nan_loi_sach")
    d["nam"] = d["nguon"].astype(str).map(NAM_BAO_CAO)
    if d["nam"].isna().any():
        raise ValueError(f"Nguồn lạ: {sorted(d.loc[d['nam'].isna(), 'nguon'].astype(str).unique())}")
    p(f"\n[1] CHUẨN HOÁ TÊN ĐƯỜNG: {len(d):,d} vụ")
    tu_dien = pd.DataFrame({"ten_goc": d["ten_duong"].dropna().unique()})
    tu_dien["ten_chuan"] = tu_dien["ten_goc"].map(chuan_hoa)
    d = d.join(gan_tuyen(d))
    thieu = d["ten_duong"].isna()
    chung = d["ten_duong"].notna() & d["nguon_ten"].ne("ten_duong")
    p(f"    Không có tên đường        : {thieu.sum():6,d} vụ ({thieu.mean():.1%})")
    p(f"    Tên chung chung           : {chung.sum():6,d} vụ ({chung.mean():.1%})"
      f"  vd: {', '.join(d.loc[chung, 'ten_duong'].value_counts().head(5).index)}")
    p(f"    Cột tên đường: {tu_dien['ten_goc'].nunique():,d} cách viết -> {tu_dien['ten_chuan'].nunique():,d} tên chuẩn")
    p("    Tuyến lấy từ đâu:")
    for ng, n in d["nguon_ten"].fillna("không xác định được").value_counts().items():
        p(f"      {ng:24s} {n:6,d} vụ ({n / len(d):.1%})")
    p(f"    -> Có tuyến xác định      : {d['ten_chuan'].notna().sum():6,d} vụ ({d['ten_chuan'].notna().mean():.1%})")
    vot = d[d["nguon_ten"].isin(["km", "dia_diem", "dia_diem (tên phố)"])]
    p("    30 vụ lấy tên tuyến từ cột km / địa điểm (ngẫu nhiên, để soát bằng mắt):")
    for _, r in vot.sample(min(30, len(vot)), random_state=1).iterrows():
        goc = r["km"] if r["nguon_ten"] == "km" else r["dia_diem"]
        p(f"      {r['tinh'][:14]:14s} {str(goc)[:58]:58s} -> {r['ten_chuan']}")
    ko = d[d["ten_chuan"].isna()]
    p("    Vụ vẫn không xác định được, theo cấp đường: "
      + ", ".join(f"{k} {v:,d}" for k, v in ko["cap_duong"].value_counts().items()))
    p("    Tên chuẩn gộp nhiều cách viết nhất:")
    gop = tu_dien.dropna().groupby("ten_chuan")["ten_goc"].agg(["size", lambda x: " | ".join(x[:6])])
    for ten, r in gop.sort_values("size", ascending=False).head(6).iterrows():
        p(f"      {ten:18s} <- {r['size']:3d} cách viết: {r.iloc[1]}")

    p("\n[2] BẢNG TUYẾN × NĂM BÁO CÁO (tuyến = tỉnh × tên chuẩn; 2020, 2021: 12 tháng, 2022: 8 tháng)")
    v = d[d["ten_chuan"].notna()].copy()
    v["dem"] = v["khung_gio"].isin(KHUNG_DEM)
    g = v.groupby(["tinh", "ten_chuan", "nam"])
    t = g.agg(vung=("vung", "first"), cap_duong=("cap_duong", lambda x: x.mode().iat[0]),
              so_vu=("ten_chuan", "size"), so_chet=("so_chet", "sum"), so_bi_thuong=("so_bi_thuong", "sum"),
              so_vu_co_chet=("co_nguoi_chet", "sum"), ti_le_dem=("dem", "mean"),
              ti_le_cuoi_tuan=("cuoi_tuan", "mean")).reset_index()
    t["so_thang"] = t["nam"].map(SO_THANG)
    t["so_nan_nhan"] = t["so_chet"] + t["so_bi_thuong"]
    t["nan_nhan_thang"] = t["so_nan_nhan"] / t["so_thang"]
    t["vu_thang"] = t["so_vu"] / t["so_thang"]
    t["ti_le_co_chet"] = t["so_vu_co_chet"] / t["so_vu"]
    t["ma_tuyen"] = t["tinh"] + " | " + t["ten_chuan"]
    p("    Tuyến nhiều nạn nhân nhất mỗi tháng (2021):")
    for _, r in t[t["nam"] == 2021].nlargest(6, "nan_nhan_thang").iterrows():
        p(f"      {r['ma_tuyen']:32s} {r['so_vu']:4d} vụ, {r['so_chet']:3d} chết, {r['so_bi_thuong']:3d} bị thương"
          f" -> {r['nan_nhan_thang']:5.1f} nạn nhân/tháng")

    p("\n[3] Lưu")
    tu_dien.to_csv(GOC / "ten_duong_chuan.csv", index=False, encoding="utf-8-sig")
    t.to_csv(GOC / "tuyen_nam.csv", index=False, encoding="utf-8-sig")
    csdl.ghi(tu_dien, TX, "ten_duong_chuan")
    csdl.ghi(t, TX, "tuyen_nam")
    p(f"    {len(tu_dien):,d} dòng -> {TX}.ten_duong_chuan | {len(t):,d} dòng -> {TX}.tuyen_nam")
    (GOC / "kiem_tra_tuyen_duong.txt").write_text("\n".join(BC), encoding="utf-8")
    print("    Đã lưu kiem_tra_tuyen_duong.txt")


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
