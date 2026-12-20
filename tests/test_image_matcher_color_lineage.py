"""图像匹配颜色关对截图压缩链路的容错测试。

worker 里模板和运行时截图走的压缩链路不同：
- 运行时发给 OCR 的截图：Windows sidecar 出 JPEG q80（色度 4:4:4），或 PNG 截图经 PIL 压成 JPEG q80（色度 4:2:0）；
- 报告里的失败截图：worker 再用 PIL 压一次 JPEG q80（4:2:0），模板通常是用画图从这张图上抠出来的。

两边压缩方式不同，逐像素比色会把彩色边缘的差异算成颜色不同（灰度分很高却被颜色关拒绝）。
这里按真实链路建模，验证「画面相同就命中、颜色确实不同才拦」。
"""

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_service.config import ServiceConfig
from ocr_service.core.image_matcher import ImageMatcher

THR = 0.9


def _encode_bgr(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _pil_jpeg(image: np.ndarray, quality: int = 80) -> np.ndarray:
    """worker compress_image_to_jpeg 的编码路径（PIL，默认色度 4:2:0），返回解码后的图。"""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image[:, :, ::-1])).save(buf, format="JPEG", quality=quality)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def _sidecar_jpeg(image: np.ndarray, quality: int = 80) -> np.ndarray:
    """Windows sidecar 截图：三个分量 1x1 采样（色度 4:4:4）的 JPEG，返回解码后的图。"""
    ok, buf = cv2.imencode(".jpg", image, [
        int(cv2.IMWRITE_JPEG_QUALITY), quality,
        int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
    ])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# runtime：运行时发给 OCR 的截图；report：报告里的截图（模板从这张图上抠）
LINEAGES = {
    "sidecar": {"runtime": _sidecar_jpeg, "report": lambda img: _pil_jpeg(_sidecar_jpeg(img))},
    "pil": {"runtime": _pil_jpeg, "report": lambda img: _pil_jpeg(_pil_jpeg(img))},
}


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y:y + h, x:x + w]


def _shift(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """画面整体平移（模拟窗口位置变化）；非整数偏移用双线性插值。"""
    frac = dx % 1 or dy % 1
    return cv2.warpAffine(
        image, np.float32([[1, 0, dx], [0, 1, dy]]), (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR if frac else cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE,
    )


def _screen(colored: bool = False) -> np.ndarray:
    """带文字和状态圆点的画面：浅灰底、标题、绿色圆点。

    colored=True 时标题用饱和蓝色，圆点也更大：彩色边缘多，对压缩差异和亚像素偏移更敏感。
    """
    img = np.full((240, 240, 3), 235, np.uint8)
    cv2.rectangle(img, (10, 10), (229, 229), (200, 200, 200), 1)
    if colored:
        cv2.putText(img, "Hello", (80, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (120, 142), 10, (0, 200, 0), -1)
    else:
        cv2.putText(img, "Hello", (78, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (120, 148), 6, (0, 200, 0), -1)
    return img


BOX = (70, 70, 100, 100)  # 文字模板在画面里的位置 (x, y, w, h)
# 窗口相对模板截图的偏移：整数（JPEG 块错位）和亚像素（缩放比例下窗口挪了不到一个像素）
OFFSETS = [(0, 0), (1, 2), (3, 5), (7, 7), (0.5, 0), (0, 0.5), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)]


def _panel(with_red_line: bool) -> np.ndarray:
    """与 test_image_matcher_color 相同的面板：可选红色/黑色 2px 横线（细红线负样本）。"""
    img = np.ones((60, 140, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (5, 5), (134, 54), (180, 180, 180), 1)
    cv2.line(img, (15, 25), (120, 25), (0, 0, 255) if with_red_line else (0, 0, 0), 2)
    cv2.putText(img, "ABC", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    return img


def _canvas_with_panel(panel_red: bool) -> np.ndarray:
    canvas = np.full((240, 240, 3), 245, np.uint8)
    canvas[90:150, 50:190] = _panel(panel_red)
    return canvas


def _canvas(line_bgr=(0, 0, 0), text_bgr=(0, 0, 0)) -> np.ndarray:
    """2px 横线 + 笔画 2px 的「Hello」，颜色可配：用来构造只差亮度（黑 vs 深灰）的负样本。"""
    panel = np.ones((60, 140, 3), dtype=np.uint8) * 255
    cv2.line(panel, (15, 25), (120, 25), line_bgr, 2)
    cv2.putText(panel, "Hello", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_bgr, 2)
    canvas = np.full((240, 240, 3), 245, np.uint8)
    canvas[90:150, 50:190] = panel
    return canvas


PANEL_BOX = (50, 90, 140, 60)  # 面板在画面里的位置 (x, y, w, h)
# 面板里有 1px 的细线和细字，斜向亚像素偏移下灰度分就不够了（那是灰度关的事），
# 这里只取灰度关能放行的偏移
PANEL_OFFSETS = [(0, 0), (2, 3), (5, 7), (0.25, 0.25), (0.5, 0)]


@pytest.fixture
def matcher() -> ImageMatcher:
    return ImageMatcher(ServiceConfig(default_match_threshold=THR, default_match_method="template"))


def _match(matcher: ImageMatcher, runtime: np.ndarray, template: np.ndarray, threshold: float = THR):
    return matcher.match_template(_encode_bgr(runtime), _encode_bgr(template), threshold=threshold)


def _assert_hit(result, label: str, x: float, y: float) -> None:
    assert result.status == "success"
    assert len(result.matches) == 1, (
        f"{label} 应命中，实际 {result.not_found_reason} "
        f"best_gray={result.best_confidence} best_color={result.best_color_confidence}"
    )
    assert abs(result.matches[0].bbox.x - x) <= 1
    assert abs(result.matches[0].bbox.y - y) <= 1


@pytest.mark.parametrize("lineage", list(LINEAGES))
@pytest.mark.parametrize("colored", [False, True])
def test_template_cut_from_report_screenshot_matches_runtime(lineage: str, colored: bool, matcher: ImageMatcher):
    """模板从报告截图抠出、运行时截图走另一条编码链路：画面相同就应命中（默认阈值 0.9）。"""
    chain = LINEAGES[lineage]
    template = _crop(chain["report"](_screen(colored=colored)), BOX)

    for dx, dy in OFFSETS:
        runtime = chain["runtime"](_shift(_screen(colored=colored), dx, dy))
        _assert_hit(_match(matcher, runtime, template), f"{lineage} colored={colored} 偏移({dx},{dy})",
                    BOX[0] + dx, BOX[1] + dy)


@pytest.mark.parametrize("lineage", list(LINEAGES))
def test_panel_template_cut_from_report_screenshot_matches(lineage: str, matcher: ImageMatcher):
    """带红线的面板模板（画面里也有红线）：各条链路、各种偏移下都应命中。"""
    chain = LINEAGES[lineage]
    template = _crop(chain["report"](_canvas_with_panel(panel_red=True)), PANEL_BOX)

    for dx, dy in PANEL_OFFSETS:
        runtime = chain["runtime"](_shift(_canvas_with_panel(panel_red=True), dx, dy))
        _assert_hit(_match(matcher, runtime, template), f"{lineage} 面板 偏移({dx},{dy})",
                    PANEL_BOX[0] + dx, PANEL_BOX[1] + dy)


@pytest.mark.parametrize("lineage", list(LINEAGES))
@pytest.mark.parametrize("paint_quality", [75, 95])
def test_template_saved_as_jpeg_by_paint_still_matches(lineage: str, paint_quality: int, matcher: ImageMatcher):
    """画图抠完直接存成 JPEG（模板多压一次）：画面相同仍应命中。"""
    chain = LINEAGES[lineage]
    template = _pil_jpeg(_crop(chain["report"](_screen(colored=True)), BOX), quality=paint_quality)

    for dx, dy in ((0, 0), (3, 5), (0.5, 0.5)):
        runtime = chain["runtime"](_shift(_screen(colored=True), dx, dy))
        _assert_hit(_match(matcher, runtime, template), f"{lineage} 画图JPEG q{paint_quality} 偏移({dx},{dy})",
                    BOX[0] + dx, BOX[1] + dy)


@pytest.mark.parametrize("lineage", list(LINEAGES))
@pytest.mark.parametrize("threshold", [0.8, 0.9])
def test_red_line_still_rejected_under_report_lineage(lineage: str, threshold: float, matcher: ImageMatcher):
    """同样的链路下，模板带红线而运行时画面是黑线：灰度关放行，仍要被颜色关拦下。"""
    chain = LINEAGES[lineage]
    template = _crop(chain["report"](_canvas_with_panel(panel_red=True)), PANEL_BOX)

    for dx, dy in PANEL_OFFSETS:
        runtime = chain["runtime"](_shift(_canvas_with_panel(panel_red=False), dx, dy))
        result = _match(matcher, runtime, template, threshold=threshold)
        assert result.matches == [], f"{lineage} 偏移({dx},{dy}) 不应命中，阈值 {threshold}"
        assert result.not_found_reason == "color_check_failed"
        assert result.best_confidence >= threshold  # 灰度关是放行的，靠颜色关拦
        assert result.best_color_confidence is not None


DARK_GRAY = (70, 70, 70)


@pytest.mark.parametrize("lineage", list(LINEAGES))
@pytest.mark.parametrize("part", ["line_bgr", "text_bgr"])
def test_brightness_only_difference_still_rejected(lineage: str, part: str, matcher: ImageMatcher):
    """只差亮度、不差色相（深灰 vs 黑，横线或文字）：灰度关放行，仍要被颜色关拦住。"""
    chain = LINEAGES[lineage]
    template = _crop(chain["report"](_canvas(**{part: DARK_GRAY})), PANEL_BOX)

    for dx, dy in PANEL_OFFSETS:
        runtime = chain["runtime"](_shift(_canvas(), dx, dy))
        result = _match(matcher, runtime, template)
        assert result.matches == [], f"{lineage} 深灰 {part} vs 黑 偏移({dx},{dy}) 不应命中"
        assert result.not_found_reason == "color_check_failed"
        assert result.best_confidence >= THR  # 灰度关是放行的，靠颜色关拦


# 测试图目录：C:\Users\Administrator\Downloads\test（不存在时跳过）
TEST_IMG_DIR = Path(r"C:\Users\Administrator\Downloads\test")


def _load(name: str) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(TEST_IMG_DIR / name), np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, f"load fail: {name}"
    return image


def _locate(image: np.ndarray, template: np.ndarray) -> tuple[int, int]:
    res = cv2.matchTemplate(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED
    )
    return cv2.minMaxLoc(res)[3]


# 真实文字模板在 0.5px 斜向偏移下灰度分就不够了（那是灰度关的事），这里只取灰度关能放行的偏移
REAL_OFFSETS = [(0, 0), (3, 5), (0.25, 0.25), (0.5, 0)]


@pytest.mark.skipif(not TEST_IMG_DIR.exists(), reason="测试图目录不存在")
@pytest.mark.parametrize("tpl", ["2.png", "3.png", "4.png"])
def test_real_report_lineage_positives_match(tpl: str, matcher: ImageMatcher):
    """真实截图：带颜色的模板从报告截图抠出，运行时走 sidecar 链路，应命中。"""
    source, raw = _load("1.png"), _load(tpl)
    h, w = raw.shape[:2]
    x, y = _locate(source, raw)
    template = _crop(LINEAGES["sidecar"]["report"](source), (x, y, w, h))

    for dx, dy in REAL_OFFSETS:
        result = _match(matcher, _sidecar_jpeg(_shift(source, dx, dy)), template)
        _assert_hit(result, f"{tpl} 偏移({dx},{dy})", x + dx, y + dy)


@pytest.mark.skipif(not TEST_IMG_DIR.exists(), reason="测试图目录不存在")
@pytest.mark.parametrize("tpl", ["5.png", "6.png"])
def test_real_report_lineage_negatives_rejected(tpl: str, matcher: ImageMatcher):
    """真实截图：带红斜线的模板（大图里没有红斜线）仍被拦下。"""
    source, template = _load("1.png"), _load(tpl)

    for dx, dy in REAL_OFFSETS + [(0.5, 0.5)]:
        result = _match(matcher, _sidecar_jpeg(_shift(source, dx, dy)), template)
        assert result.matches == [], f"{tpl} 偏移({dx},{dy}) 不应命中，实际 {result.matches}"
        # 灰度关放行的偏移下必须是颜色关拦的
        if result.best_confidence is not None and result.best_confidence >= THR:
            assert result.not_found_reason == "color_check_failed"
            assert result.best_color_confidence < THR

    same_position = _match(matcher, _sidecar_jpeg(source), template)
    assert same_position.not_found_reason == "color_check_failed"
