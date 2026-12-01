"""Slot values for templates (Stage 3.1, step 2).

Catalog values (offering names, categories, sizes, colours, packages, wards)
come from the catalog export of the website; nothing is invented except
generic surface forms (dates, body measurements, quantities, coupon-like codes).
Wards fall back to a small list of generic ward names when the website has no
delivery zone yet; the manifest records which source was used.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from shared.catalog_names import short_forms
from shared.scope import Slot

# Used only when the export has no delivery zone (the demo stack has none):
# NLU must still learn the `phuong` slot. Ward codes always come from the website.
FALLBACK_WARDS = [
    "phường Bến Thành",
    "phường Sài Gòn",
    "phường Tân Định",
    "phường Bàn Cờ",
    "phường Xuân Hòa",
    "phường Chợ Quán",
    "phường Gia Định",
    "phường Bình Thạnh",
    "phường Thạnh Mỹ Tây",
    "phường An Khánh",
    "phường Thủ Đức",
    "phường Tân Sơn Nhất",
    "phường Phú Nhuận",
    "phường Gò Vấp",
    "phường Hạnh Thông",
    "phường Tân Bình",
    "Bến Nghé",
    "Đa Kao",
    "phường 7",
    "p.12",
    "phường Linh Xuân",
]

_WEEKDAYS = [
    "thứ 2",
    "thứ 3",
    "thứ 4",
    "thứ 5",
    "thứ 6",
    "thứ 7",
    "thứ hai",
    "thứ ba",
    "thứ tư",
    "thứ năm",
    "thứ sáu",
    "thứ bảy",
    "chủ nhật",
    "cn",
    "t7",
]
_REL_DAYS = [
    "mai",
    "ngày mai",
    "mốt",
    "ngày mốt",
    "hôm nay",
    "ngày kia",
    "cuối tuần này",
    "cuối tuần sau",
]
_NUM_WORDS = {1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm", 7: "bảy", 10: "mười"}


@dataclass
class CatalogVocab:
    names: list[str]
    short_names: list[str]
    categories: list[str]
    sizes: list[str]
    colors: list[str]
    package_labels: list[str]
    package_codes: list[str]
    wards: list[str]
    ward_source: str
    sources: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> CatalogVocab:
        sv = snapshot["slot_values"]
        names = sv["ten_mau"]
        short = sorted({s for n in names for s in short_forms(n)})
        packages = [p for p in snapshot["packages"] if p["status"] == "ACTIVE"]
        wards = sv["phuong"] or FALLBACK_WARDS
        return cls(
            names=names,
            short_names=short,
            categories=sv["danh_muc"],
            sizes=sv["size"],
            colors=[c for c in sv["mau_sac"] if c.lower() != "one color"],
            package_labels=[p["label"] for p in packages],
            package_codes=[p["code"] for p in packages],
            wards=wards,
            ward_source="catalog" if sv["phuong"] else "fallback_vocab",
        )


class ValueSampler:
    def __init__(self, vocab: CatalogVocab, rng: random.Random) -> None:
        self.v = vocab
        self.rng = rng

    def sample(self, slot: Slot) -> str:
        return getattr(self, f"_{slot.value}")()

    def _pick(self, items):
        return self.rng.choice(items)

    def _ten_mau(self) -> str:
        if self.v.short_names and self.rng.random() < 0.8:
            value = self._pick(self.v.short_names)
        else:
            value = self._pick(self.v.names)
        return value.lower() if self.rng.random() < 0.4 else value

    def _danh_muc(self) -> str:
        value = self._pick(self.v.categories)
        return value.lower() if self.rng.random() < 0.5 else value

    def _size(self) -> str:
        value = self._pick(self.v.sizes)
        return value.lower() if self.rng.random() < 0.2 else value

    def _mau_sac(self) -> str:
        return self._pick(self.v.colors).lower()

    def _chieu_cao_cm(self) -> str:
        cm = self.rng.randint(145, 190)
        return self._pick(
            [
                f"{cm // 100}m{cm % 100}",
                f"{cm}cm",
                f"{cm} cm",
                f"{cm}",
                f"1m{cm % 100:02d}",
                f"{cm / 100:.2f}m".replace(".", ","),
            ]
        )

    def _can_nang_kg(self) -> str:
        kg = self.rng.randint(38, 95)
        return self._pick([f"{kg}kg", f"{kg} kg", f"{kg} ký", f"{kg} cân", f"{kg}", f"{kg} kí"])

    def _measure(self, low: int, high: int) -> str:
        n = self.rng.randint(low, high)
        return self._pick([f"{n}", f"{n}cm", f"{n} cm"])

    def _vong_nguc(self) -> str:
        return self._measure(72, 110)

    def _vong_eo(self) -> str:
        return self._measure(56, 95)

    def _vong_mong(self) -> str:
        return self._measure(78, 112)

    def _date(self) -> str:
        day, month = self.rng.randint(1, 28), self.rng.randint(1, 12)
        kind = self.rng.random()
        if kind < 0.35:
            return self._pick(
                [
                    f"{day}/{month}",
                    f"{day:02d}/{month:02d}",
                    f"{day}-{month}",
                    f"{day}/{month}/2027",
                    f"{day}.{month}",
                ]
            )
        if kind < 0.5:
            return self._pick(
                [
                    f"ngày {day}",
                    f"ngày {day} tháng {month}",
                    f"{day} tháng {month}",
                    f"mùng {min(day, 10)}",
                ]
            )
        if kind < 0.75:
            wd = self._pick(_WEEKDAYS)
            return self._pick([wd, f"{wd} tuần sau", f"{wd} này", f"{wd} tuần này"])
        return self._pick(_REL_DAYS)

    def _ngay_nhan(self) -> str:
        return self._date()

    def _ngay_tra(self) -> str:
        return self._date()

    def _so_ngay(self) -> str:
        n = self._pick([1, 2, 3, 4, 5, 7, 10])
        num = _NUM_WORDS.get(n, str(n)) if self.rng.random() < 0.3 else str(n)
        if n == 7 and self.rng.random() < 0.4:
            return self._pick(["1 tuần", "một tuần"])
        return f"{num} {self._pick(['ngày', 'ngày', 'hôm'])}"

    def _goi_thue(self) -> str:
        label = self._pick(self.v.package_labels)
        return self._pick([f"gói {label}", label, f"gói {self._pick(self.v.package_codes)}"])

    def _khung_gio(self) -> str:
        return self._pick(
            [
                "sáng",
                "buổi sáng",
                "chiều",
                "buổi chiều",
                "9h",
                "9 giờ sáng",
                "10h sáng",
                "2h chiều",
                "14h",
                "3 giờ chiều",
                "trưa",
                "đầu giờ sáng",
            ]
        )

    def _so_luong(self) -> str:
        n = self.rng.randint(1, 5)
        return _NUM_WORDS.get(n, str(n)) if self.rng.random() < 0.3 else str(n)

    def _hinh_thuc_nhan(self) -> str:
        return self._pick(
            [
                "nhận tại quầy",
                "tại cửa hàng",
                "đến shop lấy",
                "giao tận nơi",
                "ship tận nhà",
                "giao hàng",
                "shipper giao",
                "tự qua lấy",
            ]
        )

    def _phuong(self) -> str:
        return self._pick(self.v.wards)

    def _ma_giam_gia(self) -> str:
        n = self.rng.randint(3, 6)
        letters = "".join(self.rng.choice("ABCDEFGHKMNPRSTUVWXY") for _ in range(n))
        return letters + str(self.rng.randint(1, 99)) if self.rng.random() < 0.7 else letters
