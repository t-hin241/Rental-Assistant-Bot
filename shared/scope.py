"""Chatbot scope: intents and slots (Stage 1).

Used as labels by the NLU data pipeline (Stage 3), the NLU model (Stage 5) and
the router (Stage 8). Changing a value means regenerating data and retraining.
"""

from __future__ import annotations

from enum import StrEnum


class Intent(StrEnum):
    CHAO_HOI = "chao_hoi"
    TIM_MAU = "tim_mau"
    TU_VAN_SIZE = "tu_van_size"
    HOI_GIA_THUE = "hoi_gia_thue"
    KIEM_TRA_CON_HANG = "kiem_tra_con_hang"
    HOI_THANH_PHAN_BO = "hoi_thanh_phan_bo"
    HOI_TIEN_COC = "hoi_tien_coc"
    HOI_LICH_NHAN_TRA = "hoi_lich_nhan_tra"
    HOI_GIAO_NHAN = "hoi_giao_nhan"
    HOI_PHI_PHAT_SINH = "hoi_phi_phat_sinh"
    HUONG_DAN_BOOKING = "huong_dan_booking"
    TAO_BOOKING = "tao_booking"
    HUY_DOI_BOOKING = "huy_doi_booking"
    NGOAI_PHAM_VI = "ngoai_pham_vi"


class Slot(StrEnum):
    TEN_MAU = "ten_mau"
    DANH_MUC = "danh_muc"
    SIZE = "size"
    MAU_SAC = "mau_sac"
    CHIEU_CAO_CM = "chieu_cao_cm"
    CAN_NANG_KG = "can_nang_kg"
    VONG_NGUC = "vong_nguc"
    VONG_EO = "vong_eo"
    VONG_MONG = "vong_mong"
    NGAY_NHAN = "ngay_nhan"
    NGAY_TRA = "ngay_tra"
    SO_NGAY = "so_ngay"
    GOI_THUE = "goi_thue"
    KHUNG_GIO = "khung_gio"
    SO_LUONG = "so_luong"
    HINH_THUC_NHAN = "hinh_thuc_nhan"
    PHUONG = "phuong"
    MA_GIAM_GIA = "ma_giam_gia"


# No slot for name, phone or full address: the website profile and the booking
# form hold those (D39, D40, T5).
