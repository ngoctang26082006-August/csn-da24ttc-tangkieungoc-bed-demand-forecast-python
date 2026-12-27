# Phân tích nhu cầu sử dụng giường bệnh và dự báo lượng bệnh nhân nhập viện khẩn cấp

Đồ án thực tập cơ sở ngành – Khoa Công nghệ Thông tin, Trường Kỹ thuật và Công nghệ.

| | |
|---|---|
| **Sinh viên thực hiện** | Tăng Kiều Ngọc |
| **MSSV** | 110124246 |
| **Lớp** | DA24TTC |
| **Giảng viên hướng dẫn** | ThS. Phan Thị Phương Nam |
| **Email** | ngoctang.26082006@gmail.com |
| **Điện thoại** | 0345596081 |
| **Ngôn ngữ** | Python |

## Mục tiêu

Phân tích khả năng tiếp nhận của bốn khoa và dự báo nhu cầu nhập viện theo tuần. Nghiên cứu dùng số lượt xin nhập viện tại khoa Cấp cứu làm chỉ tiêu đại diện cho nhu cầu khẩn cấp vì dữ liệu thiếu nhãn phân loại từng người bệnh.

## Sử dụng

- [Hướng dẫn chạy](setup/HUONG_DAN.md) · [Mã nguồn Google Colab](scr/Ph%C3%A2n%20t%C3%ADch%20nhu%20c%E1%BA%A7u%20s%E1%BB%AD%20d%E1%BB%A5ng%20gi%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20v%C3%A0%20d%E1%BB%B1%20b%C3%A1o%20l%C6%B0%E1%BB%A3ng%20b%E1%BB%87nh%20nh%C3%A2n%20nh%E1%BA%ADp%20vi%E1%BB%87n%20kh%E1%BA%A9n%20c%E1%BA%A5p.ipynb) · [Giao diện HTML](setup/MO_NGAY_V10.html) (tải về để mở).
- [Báo cáo PDF](thesis/pdf/baocao-csn-tangkieungoc-da24ttc.pdf) · [Bản Word](thesis/doc/baocao-csn-tangkieungoc-da24ttc.docx) · [Poster 60 × 90 cm](thesis/abs/poster-csn-tangkieungoc-da24ttc.pdf).

## Dữ liệu và phương pháp

Nguồn mô phỏng [Hospital Beds Management](https://www.kaggle.com/datasets/jaderz/hospital-beds-management). Dữ liệu tuần gồm 4 khoa × 52 tuần. Chương trình so sánh 27 cấu hình gồm Naive, trung bình lịch sử, trung bình trượt, làm mịn mũ và ARIMA. Các tuần 21–40 dùng để lựa chọn mô hình, tuần 41–52 để kiểm tra theo ba đợt, mỗi đợt bốn tuần.

Phương án độc lập chọn theo RMSE. Phương án nhất quán chọn cặp mô hình cho số giường và nhu cầu, rồi suy ra số lượt nhận và từ chối theo quy tắc mô phỏng. Đánh giá bằng MAE, RMSE và sMAPE.

## Kết quả

Tại khoa Cấp cứu, MA8 đạt MAE 45,25 lượt/tuần trong 12 tuần kiểm tra, so với 51,58 của Naive. Trong sáu tuần nhu cầu cao, MA8 có MAE cao hơn Naive 5,83 lượt/tuần.

| Dự báo tuần 53–56 | Xin nhập viện | Được nhận | Bị từ chối |
|---|---:|---:|---:|
| Khoa Cấp cứu | 535 | 108 | 427 |
| Tổng bốn khoa | 1.306 | 582 | 724 |

Các kết quả chỉ áp dụng cho dữ liệu mô phỏng. Số lượt từ chối không cho biết trực tiếp số giường cần bổ sung.

## Thư mục

- `scr/` chứa sổ tay Python.
- `setup/` chứa giao diện, hướng dẫn và hai tệp dữ liệu trong `data/`.
- `progress-report/` chứa báo cáo tiến độ từng tuần.
- `thesis/` chứa báo cáo Word, PDF, poster và dữ liệu thư mục Zotero trong `refs/`.
