"""
图像匹配颜色校验测试。

验证方案3：灰度粗匹配 + 颜色二次校验。
"""

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# 确保可导入项目包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_service.config import ServiceConfig
from ocr_service.core.image_matcher import ImageMatcher


def _encode_bgr(image: np.ndarray) -> str:
    """将 BGR 图像编码为 Base64 字符串。"""
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _make_panel(with_red_line: bool) -> np.ndarray:
    """构造带文字的面板，可选红色/黑色横线。"""
    img = np.ones((60, 140, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (5, 5), (134, 54), (180, 180, 180), 1)
    line_color = (0, 0, 255) if with_red_line else (0, 0, 0)  # BGR
    cv2.line(img, (15, 25), (120, 25), line_color, 2)
    cv2.putText(img, "ABC", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    return img


@pytest.fixture
def matcher() -> ImageMatcher:
    """使用固定阈值的匹配器，避免受全局配置影响。"""
    config = ServiceConfig(default_match_threshold=0.8, default_match_method="template")
    return ImageMatcher(config=config)


def test_red_line_template_should_not_match_black_line_source(matcher: ImageMatcher):
    """小图有红线、大图同结构但无红线时，不应匹配成功。"""
    template = _make_panel(with_red_line=True)

    source = np.ones((220, 320, 3), dtype=np.uint8) * 245
    # 大图粘贴“无红线”版本到已知位置
    panel = _make_panel(with_red_line=False)
    source[80:140, 90:230] = panel

    result = matcher.match_template(
        source_data=_encode_bgr(source),
        template_data=_encode_bgr(template),
        threshold=0.8,
    )

    assert result.status == "success"
    assert result.matches == [], (
        f"颜色不同应被过滤，却得到匹配: "
        f"{[m.to_dict() for m in result.matches]}"
    )


def test_red_line_template_should_match_red_line_source(matcher: ImageMatcher):
    """小图和大图都有红线时，应匹配成功。"""
    template = _make_panel(with_red_line=True)

    source = np.ones((220, 320, 3), dtype=np.uint8) * 245
    panel = _make_panel(with_red_line=True)
    source[80:140, 90:230] = panel

    result = matcher.match_template(
        source_data=_encode_bgr(source),
        template_data=_encode_bgr(template),
        threshold=0.8,
    )

    assert result.status == "success"
    assert len(result.matches) == 1
    match = result.matches[0]
    assert match.confidence >= 0.8
    # 粘贴位置 (90, 80)
    assert abs(match.bbox.x - 90) <= 2
    assert abs(match.bbox.y - 80) <= 2


def test_match_all_also_filters_color_mismatch(matcher: ImageMatcher):
    """多目标匹配同样要做颜色二次校验。"""
    template = _make_panel(with_red_line=True)

    source = np.ones((300, 400, 3), dtype=np.uint8) * 245
    # 正确目标：有红线
    source[40:100, 40:180] = _make_panel(with_red_line=True)
    # 干扰目标：结构相同但无红线
    source[160:220, 200:340] = _make_panel(with_red_line=False)

    result = matcher.match_all(
        source_data=_encode_bgr(source),
        template_data=_encode_bgr(template),
        threshold=0.8,
    )

    assert result.status == "success"
    assert len(result.matches) == 1
    match = result.matches[0]
    assert abs(match.bbox.x - 40) <= 2
    assert abs(match.bbox.y - 40) <= 2


def test_default_match_threshold_is_0_9():
    """默认匹配置信度应为 0.9。"""
    from ocr_service.config import ServiceConfig

    config = ServiceConfig()
    assert config.default_match_threshold == 0.9


@pytest.mark.parametrize(
    "frac, expected",
    [(0.0, 1.0), (0.005, 0.925), (0.01, 0.85), (0.02, 0.70), (0.05, 0.25), (0.0667, 0.0), (0.2, 0.0)],
)
def test_color_score_calibration(frac: float, expected: float):
    """颜色打分按极大色差像素占比线性计：1%→0.85、2%→0.70、≥6.67%→0。"""
    assert ImageMatcher._score_from_frac(frac) == pytest.approx(expected, abs=1e-3)


def test_color_score_counts_block_color_difference():
    """成片的颜色差异按面积计入：一半面积不同 → 颜色分 0；完全相同 → 1.0；尺寸不一致 → 0。"""
    tpl = np.full((40, 40, 3), 128, dtype=np.uint8)
    half_red = tpl.copy()
    half_red[:20] = (0, 0, 255)  # BGR 红

    score, frac = ImageMatcher._color_score(half_red, tpl)
    assert abs(frac - 0.5) < 0.03  # 分界处是平滑过渡，略有出入
    assert score == 0.0

    score, frac = ImageMatcher._color_score(tpl.copy(), tpl)
    assert (score, frac) == (1.0, 0.0)

    score, _ = ImageMatcher._color_score(np.zeros((10, 10, 3), np.uint8), np.zeros((11, 11, 3), np.uint8))
    assert score == 0.0


def test_color_score_ignores_scattered_pixel_differences():
    """零散的单个像素差异（压缩噪声）平滑后不计入。"""
    tpl = np.full((100, 100, 3), 128, dtype=np.uint8)
    patch = tpl.copy()
    patch[3::6, 3::6] = (0, 0, 255)  # 间隔 5px 的红色杂点，共 256 个（2.56%）

    score, frac = ImageMatcher._color_score(patch, tpl)

    assert frac == 0.0
    assert score == 1.0


def test_color_score_ignores_small_brightness_drift():
    """整体亮度小幅漂移（灰阶差 32 级，ΔL*≈11）不算颜色差异。"""
    tpl = np.full((40, 40, 3), 128, dtype=np.uint8)
    patch = np.full((40, 40, 3), 160, dtype=np.uint8)

    score, frac = ImageMatcher._color_score(patch, tpl)

    assert (score, frac) == (1.0, 0.0)


def test_color_score_counts_brightness_only_difference():
    """只差亮度、不差色相的差异照常计入：整体灰阶差 40 级 → 0 分；黑线 vs 深灰线 → 低于 0.8。"""
    tpl = np.full((40, 40, 3), 128, dtype=np.uint8)
    score, frac = ImageMatcher._color_score(np.full((40, 40, 3), 168, dtype=np.uint8), tpl)
    assert (score, frac) == (0.0, 1.0)

    black_line = _make_panel(with_red_line=False)
    dark_gray_line = black_line.copy()
    cv2.line(dark_gray_line, (15, 25), (120, 25), (70, 70, 70), 2)
    score, _ = ImageMatcher._color_score(dark_gray_line, black_line)
    assert score < 0.8


def test_color_score_aligns_subpixel_shift(monkeypatch):
    """候选区域相对模板错开 0.75 像素（灰度定位取整后可能剩这么多）：对齐后不算颜色差异；关掉对齐就会被拒。"""
    tpl = np.full((60, 60, 3), 235, dtype=np.uint8)
    cv2.putText(tpl, "Hi", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)  # 蓝色粗体
    cv2.circle(tpl, (44, 44), 8, (0, 200, 0), -1)  # 绿色圆点
    patch = cv2.warpAffine(
        tpl, np.float32([[1, 0, 0.75], [0, 1, 0.75]]), (60, 60), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    aligned, _ = ImageMatcher._color_score(patch, tpl)
    assert aligned >= 0.9

    monkeypatch.setattr(ImageMatcher, "COLOR_SUBPIXEL_ALIGN", False)
    unaligned, _ = ImageMatcher._color_score(patch, tpl)
    assert unaligned < 0.9


# 测试图目录：C:\Users\Administrator\Downloads\test
TEST_IMG_DIR = Path(r"C:\Users\Administrator\Downloads\test")


def _encode_file_jpeg90(name: str) -> str:
    """读取测试图 -> JPEG q=90 重编码 -> Base64。

    这是 2026-08 标定颜色关时的条件（双方都压 q90）；worker 现在是模板原图透传、
    运行时截图 q80，按真实链路建模的用例见 test_image_matcher_color_lineage.py。
    """
    img = cv2.imdecode(np.fromfile(str(TEST_IMG_DIR / name), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, f"load fail: {name}"
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


@pytest.fixture
def real_matcher() -> ImageMatcher:
    return ImageMatcher(ServiceConfig(default_match_threshold=0.9, default_match_method="template"))


@pytest.mark.skipif(not TEST_IMG_DIR.exists(), reason="测试图目录不存在")
@pytest.mark.parametrize("src,tpl", [
    ("11.png", "22.png"),
    ("11.png", "33.png"),
    ("1.png", "4.png"),
    ("1.png", "2.png"),
    ("1.png", "3.png"),
])
def test_real_positive_pairs_match_under_jpeg(real_matcher, src, tpl):
    """正样本：双方 JPEG q=90 后仍应命中（confidence=gray≥0.9，且颜色关通过）。"""
    result = real_matcher.match_template(
        source_data=_encode_file_jpeg90(src),
        template_data=_encode_file_jpeg90(tpl),
        threshold=0.9,
    )
    assert result.status == "success"
    assert len(result.matches) == 1, f"{tpl} in {src} 应命中，实际 {len(result.matches)}"
    assert result.matches[0].confidence >= 0.9


@pytest.mark.skipif(not TEST_IMG_DIR.exists(), reason="测试图目录不存在")
@pytest.mark.parametrize("src,tpl", [
    ("1.png", "5.png"),
    ("1.png", "6.png"),
])
def test_real_negative_pairs_rejected_by_color_gate(real_matcher, src, tpl):
    """负样本（细红线）：灰度关可能过，但颜色关必须淘汰，最终无匹配。"""
    result = real_matcher.match_template(
        source_data=_encode_file_jpeg90(src),
        template_data=_encode_file_jpeg90(tpl),
        threshold=0.9,
    )
    assert result.status == "success"
    assert result.matches == [], f"{tpl} in {src} 不应命中，实际 {result.matches}"
