# Tai nạn giao thông đường bộ Việt Nam: phân cụm tuyến đường theo mức nguy hiểm

Đồ án Khai thác dữ liệu, Nhóm 6. Dữ liệu tai nạn do Cục CSGT tổng hợp, 15/12/2019 – 14/08/2022 (32 tháng, 33.062 vụ).

**Bài toán.** Mỗi tuyến = tỉnh × tên đường đã chuẩn hoá. Gán cho mỗi tuyến một trong ba nhãn **Ít nguy hiểm / Trung bình / Nguy hiểm** bằng K-Means (k = 3) trên log(1 + số nạn nhân mỗi tháng), để chỉ ra các tuyến cần ưu tiên kiểm tra, cải tạo.

## Kết quả chính

- 446 tuyến có từ 10 vụ được gán nhãn: 266 ít nguy hiểm, 129 trung bình, 51 nguy hiểm. Ngưỡng: 0,96 và 2,60 nạn nhân/tháng. K-Means chạy 50 lần khởi tạo và được kiểm tra khớp lời giải tối ưu chính xác.
- 51 tuyến nguy hiểm (11% số tuyến) có 44% số người chết của các tuyến được gán nhãn; 46 tuyến giữ nhãn nguy hiểm ít nhất 2 trong 3 năm.
- Đánh giá: silhouette 0,63, Davies–Bouldin 0,50, Calinski–Harabasz 1.314. So với AHC Ward, AHC average, GMM và chia 3 nhóm đều trong bảng `danh_gia_mo_hinh`. GMM cho nhãn bền qua năm hơn (77% so với 64%); nhóm giữ K-Means vì CH cao nhất và ranh giới là hai ngưỡng dễ giải thích.

## Cấu trúc

```
TNGT.py                     app Streamlit (chạy: streamlit run TNGT.py)
app_pages/                  các trang của app, theo 4 bước
du_lieu.py                  hàm đọc dữ liệu dùng chung cho app
requirements.txt
data_drive/                 3 file Excel gốc (tự tải từ Google Drive, không đưa lên git)
bai_tap_lon/
  csdl.py                   đọc / ghi PostgreSQL (hoặc SQLite)
  1_thu_thap_du_lieu/       Bước 1 – thu_thap.py: tải, tích hợp 3 năm, kiểm tra, từ điển dữ liệu
  2_tien_xu_ly/             Bước 2 – tien_xu_ly.py: làm sạch, chuẩn hoá
  3_xu_ly_du_lieu/          Bước 3 – tuyen_duong.py: chuẩn hoá tên đường, gộp theo tuyến × năm
  4_mo_hinh_tuyen/          Bước 4 – mo_hinh_tuyen.py: chọn K, K-Means, đánh giá, lưu mô hình
                            gan_nhan.py: dùng mô hình đã lưu để gán nhãn và theo dõi
```

Mỗi script in từng thao tác ra màn hình và ghi một báo cáo `kiem_tra_*.txt` cạnh nó.

## Cài đặt

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Cơ sở dữ liệu: PostgreSQL, database `tngt`. Chuỗi kết nối lấy từ biến môi trường `PDM_CSDL` (mặc định `postgresql+psycopg://postgres@localhost:5432/tngt`). Mật khẩu đặt trong biến môi trường hoặc file `pgpass` của PostgreSQL, **không ghi vào code**. Chạy thử không cần PostgreSQL:

```
set PDM_CSDL=sqlite:///D:/PDM/tngt.db
```

## Chạy lại toàn bộ (từ thư mục D:\PDM)

```
.venv\Scripts\python bai_tap_lon\1_thu_thap_du_lieu\thu_thap.py
.venv\Scripts\python bai_tap_lon\2_tien_xu_ly\tien_xu_ly.py
.venv\Scripts\python bai_tap_lon\3_xu_ly_du_lieu\tuyen_duong.py
.venv\Scripts\python bai_tap_lon\4_mo_hinh_tuyen\mo_hinh_tuyen.py
.venv\Scripts\streamlit run TNGT.py
```

Kết quả lưu trong các schema `thu_thap`, `tien_xu_ly`, `mo_hinh_tuyen`, mỗi bảng kèm một file CSV cùng tên.

## Dùng mô hình đã lưu

`mo_hinh_tuyen.py` lưu `bai_tap_lon/4_mo_hinh_tuyen/mo_hinh_k_means.joblib` (mô hình, thứ tự nhãn, hai ngưỡng, tỉ lệ nhãn lúc huấn luyện, phiên bản scikit-learn), rồi nạp lại và kiểm tra gán đúng 446/446 tuyến.

```python
from gan_nhan import gan_nhan, gan_nhan_bang, theo_doi
gan_nhan(so_chet=20, so_bi_thuong=40, so_thang=12, so_vu=30)   # "Nguy hiểm"
```

```
.venv\Scripts\python bai_tap_lon\4_mo_hinh_tuyen\gan_nhan.py --vu 30 --chet 20 --bi-thuong 40 --thang 12
.venv\Scripts\python bai_tap_lon\4_mo_hinh_tuyen\gan_nhan.py --file tuyen_moi.csv
```

File CSV cần các cột `so_vu, so_chet, so_bi_thuong, so_thang`. Tuyến có ít vụ hơn mức tối thiểu (10 vụ cho 32 tháng, tỉ lệ theo số tháng: 8 tháng cần 3 vụ) nhận nhãn "Chưa đủ dữ liệu". App Streamlit có trang **Gán nhãn tuyến mới** làm việc tương tự.

## Theo dõi và huấn luyện lại

`theo_doi` so dữ liệu mới với lúc huấn luyện: tỉ lệ mỗi nhãn (cảnh báo khi lệch quá 10 điểm %) và hai ngưỡng nếu huấn luyện lại trên dữ liệu mới (cảnh báo khi lệch quá 25%). Thử trên riêng năm 2022 (8 tháng): không cảnh báo. Khi có cảnh báo, hoặc khi có thêm một năm dữ liệu, chạy lại `tuyen_duong.py` và `mo_hinh_tuyen.py` trên toàn bộ dữ liệu; file mô hình được ghi đè.

## Giới hạn

- Nhãn đo số người bị nạn được ghi nhận, chưa chia theo chiều dài tuyến và lưu lượng xe.
- Chỉ tuyến có từ 10 vụ được gán nhãn (60% số vụ có tuyến); 23% số vụ không xác định được tuyến.
- Nhãn đo tổng nạn nhân, không riêng số chết: 66 tuyến ít nguy hiểm vẫn có từ 10 người chết.
- 47% số vụ có người chết: dữ liệu nhiều khả năng chỉ gồm các vụ đủ nặng để được báo cáo.
