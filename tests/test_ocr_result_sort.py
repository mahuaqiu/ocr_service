"""ocr_result 排序单元测试：按行重排（行间从上到下，行内从左到右）。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_service.models.ocr_result import (
    OCRResult,
    Point,
    TextBlock,
    sort_by_line,
)


def _block(text: str, x: int, y: int, height: int = 10) -> TextBlock:
    """构造中心点为 (x, y)、字高为 height 的文字块。"""
    half = height // 2
    return TextBlock(
        text=text,
        confidence=0.9,
        bbox=[[x - 10, y - half], [x + 10, y - half], [x + 10, y - half + height], [x - 10, y - half + height]],
        center=Point(x=x, y=y),
    )


def test_sort_same_line_left_to_right():
    blocks = [_block("C", 200, 100), _block("A", 10, 100), _block("B", 100, 100)]
    assert [b.text for b in sort_by_line(blocks)] == ["A", "B", "C"]


def test_sort_lines_top_to_bottom():
    blocks = [_block("下", 50, 140), _block("上", 50, 40)]
    assert [b.text for b in sort_by_line(blocks)] == ["上", "下"]


def test_sort_joins_line_by_adjacent_block_not_line_head():
    # A(100) 与 B(125) 差 25 超出同行容差（字高 10 → 12px），B 另起一行；
    # C(135) 与 B 只差 10，归入 B 所在行——不再拿行首 A（差 35）来判定
    a = _block("A", 10, 100)
    b = _block("B", 200, 125)
    c = _block("C", 20, 135)
    assert [t.text for t in sort_by_line([c, b, a])] == ["A", "C", "B"]


@pytest.mark.parametrize("height", [10, 14, 18, 24])
def test_toolbar_row_with_vertical_drift_stays_one_line_left_to_right(height):
    """实际场景：底部工具栏各控件中心 y 从 629 漂到 660（跨度 31px），视觉上是同一行。

    旧行首锚点 + 固定 30px 会把「静音」（离行首 31px）踢到下一行，返回顺序变成
    B6, Bxxx, C更多, D离开, E更多, A静音。新规则整行按 x 从左到右。
    """
    row = [
        ("A静音", 48, 660), ("B6", 468, 629), ("Bxxx", 525, 638),
        ("C更多", 729, 650), ("D离开", 948, 647), ("E更多", 1288, 647),
    ]
    blocks = [_block(text, x, y, height) for text, x, y in row]
    # 乱序输入，模拟 PaddleOCR 的检测顺序
    shuffled = [blocks[i] for i in (3, 0, 5, 1, 4, 2)]

    assert [b.text for b in sort_by_line(shuffled)] == [text for text, _, _ in row]


@pytest.mark.parametrize("pitch", [18, 20, 28])
def test_dense_rows_smaller_than_30px_pitch_are_not_merged(pitch):
    """小字（字高 12/14）密集文本：行距小于 30px 的相邻行不能并成一行、按列交错返回。"""
    blocks = []
    for r in range(2):
        for c in range(4):
            blocks.append(_block(f"r{r}c{c}", 100 + c * 60, 100 + r * pitch, 14))

    expected = [f"r0c{c}" for c in range(4)] + [f"r1c{c}" for c in range(4)]
    assert [b.text for b in sort_by_line(blocks)] == expected


def test_dense_rows_with_small_skew_are_not_merged():
    """每行带 4px 倾斜漂移、行距 20px：行尾与下一行行首只差 16px，仍应分行。"""
    blocks = []
    for r in range(2):
        for c in range(4):
            blocks.append(_block(f"r{r}c{c}", 100 + c * 60, 100 + r * 20 + c, 14))

    expected = [f"r0c{c}" for c in range(4)] + [f"r1c{c}" for c in range(4)]
    assert [b.text for b in sort_by_line(blocks)] == expected


def test_line_gap_tolerance_scales_with_text_height():
    """同样的 20px 中心差：小字（容差 12）视为两行，大字（容差 30）视为同一行。"""
    small = [_block("上", 10, 100, 10), _block("下", 500, 120, 10)]
    assert [b.text for b in sort_by_line(small)] == ["上", "下"]

    large = [_block("右", 500, 120, 40), _block("左", 10, 100, 40)]
    assert [b.text for b in sort_by_line(large)] == ["左", "右"]


def test_mixed_heights_use_the_smaller_one_for_tolerance():
    """高低混排：同行容差取两块中较小的字高，避免大字把相邻行吸进来。"""
    blocks = [_block("大", 10, 100, 40), _block("小", 500, 120, 10)]
    assert [b.text for b in sort_by_line(blocks)] == ["大", "小"]


def test_drift_chain_is_cut_by_line_spread_cap():
    """阶梯状漂移（每块比上一块低 10px、共 60px）：逐块都满足同行容差，
    但行内总跨度超过上限（字高 10 → 36px）后必须换行，不能一路串成一行。"""
    blocks = [_block(f"s{i}", 700 - i * 100, 100 + i * 10, 10) for i in range(7)]

    # 行 1：s0~s3（跨度 30）；行 2：s4~s6（跨度 20）。行内各自按 x 升序
    assert [b.text for b in sort_by_line(blocks)] == ["s3", "s2", "s1", "s0", "s6", "s5", "s4"]


def test_missing_bbox_falls_back_to_minimum_gap():
    """bbox 缺失（高度按 0 处理）时使用最小同行容差，不抛异常。"""
    broken = TextBlock(text="坏", confidence=0.9, bbox=[], center=Point(x=10, y=100))
    below = _block("下", 300, 130, 10)
    assert [b.text for b in sort_by_line([below, broken])] == ["坏", "下"]


def test_sort_two_lines_mixed_input():
    # 第一行: 甲(60,100) 乙(250,100)；第二行: 丙(70,140) 丁(260,140)
    blocks = [_block("乙", 250, 100), _block("丁", 260, 140), _block("丙", 70, 140), _block("甲", 60, 100)]
    assert [b.text for b in sort_by_line(blocks)] == ["甲", "乙", "丙", "丁"]


def test_sort_empty_and_single():
    assert sort_by_line([]) == []
    single = [_block("单", 5, 5)]
    assert [b.text for b in sort_by_line(single)] == ["单"]


def test_parse_from_paddleocr_returns_line_order():
    # 输入乱序：乙(250,100) 丁(260,140) 丙(70,140) 甲(60,100)
    ocr_result = [
        {
            "rec_texts": ["乙", "丁", "丙", "甲"],
            "rec_scores": [0.9, 0.9, 0.9, 0.9],
            "rec_boxes": [
                [200, 90, 300, 110],
                [210, 135, 310, 145],
                [20, 135, 120, 145],
                [10, 95, 110, 105],
            ],
        }
    ]
    result = OCRResult.parse_from_paddleocr(ocr_result)
    assert [t.text for t in result] == ["甲", "乙", "丙", "丁"]
