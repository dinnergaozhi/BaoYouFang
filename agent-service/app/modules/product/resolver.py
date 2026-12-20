"""Resolve a product name against the active catalog without guessing IDs."""
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol


class CatalogProduct(Protocol):
    id: int
    name: str


# Keys are catalog names. IDs always come from the current database.
ALIASES = {
    "达尔文宝贝计划12号": ("达尔文", "达尔文宝贝12号", "宝贝计划12号", "达尔文宝贝计划12号重疾险"),
    "达尔文12号重大疾病保险": ("达尔文", "达尔文12号", "达尔文12号重疾险", "复星联合达尔文12号"),
    "复星联合医联有盟重疾险": ("医联有盟", "医联有盟重疾险", "复星联合医联有盟", "复星联合医联有盟重大疾病保险"),
    "众安尊享e生百万医疗险2026版": ("尊享e生百万医疗险2026版", "众安尊享e生2026版", "尊享e生2026版", "尊享e生2026"),
    "中英人寿福满佳C款（悦享版）": ("福满佳C款悦享版", "中英人寿福满佳C款", "福满佳C款"),
    "太保福有余2025": ("福有余2025", "太平洋福有余2025", "太保福有余2025终身寿险"),
    "新华人寿E增福优享版": ("E增福优享版", "新华E增福优享版"),
    "人保小学童2号Pro学平险": ("小学童2号Pro", "小学童2号Pro学平险", "人保小学童2号Pro"),
}

for version in ("个人版", "转保版"):
    ALIASES[f"复星联合星相守2号长期医疗险（{version}）"] = tuple(
        f"{prefix}星相守2号{kind}{suffix}"
        for prefix in ("", "复星联合")
        for kind in ("", "长期医疗险")
        for suffix in ("", version)
    )

for version in ("标准版", "玫瑰版"):
    edition = "" if version == "标准版" else version
    ALIASES[f"太平洋小蜜蜂6号{edition}综合意外险"] = tuple(
        f"{prefix}{name}"
        for prefix in ("", "太平洋")
        for name in ("小蜜蜂6号", f"小蜜蜂6号{version}", f"{version}小蜜蜂6号",
                     f"小蜜蜂6号{version}综合意外险", f"小蜜蜂6号综合意外险{version}")
    )


def normalize(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).casefold()
    text = re.sub(r"[\s()【】《》·_-]+", "", text)
    # Convert only known numbered editions, never years or arbitrary substrings.
    return re.sub(r"(?<![零一二三四五六七八九十百])(?:十二|二|六)(?=号)",
                  lambda m: {"十二": "12", "二": "2", "六": "6"}[m[0]], text)


@dataclass(frozen=True)
class Resolution:
    status: Literal["matched", "ambiguous", "not_found"]
    product_id: int | None = None
    candidates: tuple[str, ...] = ()


class ProductResolver:
    def __init__(self, products: Iterable[CatalogProduct]):
        aliases = {normalize(k): v for k, v in ALIASES.items()}
        self.index = defaultdict(dict)
        for product in products:
            for name in (product.name, *aliases.get(normalize(product.name), ())):
                self.index[normalize(name)][product.id] = product.name

    def resolve(self, product_name: str) -> Resolution:
        matches = self.index.get(normalize(product_name))
        if not matches:
            return Resolution("not_found")
        if len(matches) > 1:
            return Resolution("ambiguous", candidates=tuple(matches.values()))
        return Resolution("matched", product_id=next(iter(matches)))
