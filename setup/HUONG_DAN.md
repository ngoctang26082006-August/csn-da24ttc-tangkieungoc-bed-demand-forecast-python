# Hướng dẫn sử dụng

## Xem kết quả đã tính
Tải [MO_NGAY_V10.html](MO_NGAY_V10.html) về máy rồi mở bằng trình duyệt. Chọn tab **Dự báo**, chọn **Cấp cứu** và **Số ca xin nhập viện**. Bốn tuần 53–56 lần lượt có 141, 134, 128 và 132 lượt dự báo, tổng cộng 535 lượt.

## Tính lại trên Google Colab
1. Tải [sổ tay](../scr/Ph%C3%A2n%20t%C3%ADch%20nhu%20c%E1%BA%A7u%20s%E1%BB%AD%20d%E1%BB%A5ng%20gi%C6%B0%E1%BB%9Dng%20b%E1%BB%87nh%20v%C3%A0%20d%E1%BB%B1%20b%C3%A1o%20l%C6%B0%E1%BB%A3ng%20b%E1%BB%87nh%20nh%C3%A2n%20nh%E1%BA%ADp%20vi%E1%BB%87n%20kh%E1%BA%A9n%20c%E1%BA%A5p.ipynb) rồi mở qua **Tệp → Tải sổ tay lên** tại [Google Colab](https://colab.research.google.com/).
2. Giữ nguyên ô `tai_csv_moi` ở trạng thái bỏ chọn để dùng 208 dòng đã nhúng. Nếu chọn tải tệp, dùng [khoa_theo_tuan.csv](data/khoa_theo_tuan.csv). Tệp benh_nhan.csv chỉ phục vụ phân tích bổ sung.
3. Chọn **Chạy tất cả** (Ctrl + F9). Xem bốn biểu đồ tuần 53–56 ở mục 8.
4. Sau thông báo tạo giao diện và 18 bảng CSV, tải ZIP và giải nén. Mở MO_NGAY_V10.html trong thư mục vừa giải nén để xem kết quả lần chạy mới.

## Chạy Jupyter trên máy
Từ thư mục gốc của dự án, chạy lần lượt trong môi trường Python riêng.

```bash
python -m pip install pandas numpy matplotlib statsmodels openpyxl threadpoolctl ipython notebook
python -m notebook
```

Mở tệp .ipynb trong thư mục scr và chạy tất cả các ô với dữ liệu nhúng. Khi không có Google Colab, ô cuối in đường dẫn ZIP trong thư mục tạm. Sao chép ZIP ra nơi lưu trữ trước khi dọn thư mục tạm.
