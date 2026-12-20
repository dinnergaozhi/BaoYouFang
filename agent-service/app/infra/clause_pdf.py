from io import BytesIO
from itertools import groupby
import re

from pypdf import PageObject, PdfReader


_SHARED_PRODUCTS = {
    "复星联合优选二号长期住院医疗险(星相守2号)条款.pdf": {4, 5},
    "太平洋小蜜蜂6号综合意外险条款.pdf": {10, 11},
}
_PRODUCT_HEADER = re.compile(r"(?:医疗险|意外险)\s*/\s*产品编号\s+(\d+)")


def shared_clause_pages(
    data: bytes, filename: str, product_id: int
) -> list[tuple[int, PageObject]] | None:
    """Select a product's complete section and preserve original page numbers."""
    expected = _SHARED_PRODUCTS.get(filename)
    if expected is None:
        return None
    if product_id not in expected:
        raise ValueError(f"{filename} 未配置产品 {product_id} 的条款")

    groups = []
    for number, page in enumerate(PdfReader(BytesIO(data)).pages, start=1):
        headers = "\n".join(page.extract_text().splitlines()[:5])
        matches = _PRODUCT_HEADER.findall(headers)
        if len(matches) != 1:
            raise ValueError(f"{filename} 第 {number} 页缺少唯一的产品编号页眉")
        groups.append((int(matches[0]), number, page))

    sections = [(key, [(number, page) for _, number, page in pages])
                for key, pages in groupby(groups, key=lambda row: row[0])]
    if len(sections) != len(expected) or {key for key, _ in sections} != expected:
        raise ValueError(f"{filename} 中的产品分段无效，预期编号 {sorted(expected)}")
    return dict(sections)[product_id]
