"""图像匹配 check_color 开关测试：关闭颜色关后只按灰度相似度判定。"""

import asyncio
import base64
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_service.api.routes import image_match, image_match_near_text
from ocr_service.api.schemas import ImageMatchRequest, TextNearImageRequest
from ocr_service.config import ServiceConfig
from ocr_service.core.image_matcher import ImageMatcher
from ocr_service.models.match_result import BoundingBox, ImageMatchResult, MatchResult, Point
from ocr_service.models.ocr_result import TextBlock


def _encode_bgr(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _make_panel(with_red_line: bool) -> np.ndarray:
    """与 test_image_matcher_color 相同的面板：可选红色/黑色横线。"""
    img = np.ones((60, 140, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (5, 5), (134, 54), (180, 180, 180), 1)
    cv2.line(img, (15, 25), (120, 25), (0, 0, 255) if with_red_line else (0, 0, 0), 2)
    cv2.putText(img, "ABC", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    return img


def _source_with(panel_red: bool) -> np.ndarray:
    """红线模板贴在 (90, 80) 的大图；panel_red=False 时结构相同但横线是黑色。"""
    source = np.ones((220, 320, 3), dtype=np.uint8) * 245
    source[80:140, 90:230] = _make_panel(with_red_line=panel_red)
    return source


@pytest.fixture
def matcher() -> ImageMatcher:
    config = ServiceConfig(default_match_threshold=0.8, default_match_method="template")
    return ImageMatcher(config=config)


def test_check_color_false_lets_gray_match_pass(matcher: ImageMatcher):
    """关闭颜色关：红线模板在黑色横线大图上灰度过关即命中，且不带颜色诊断。"""
    result = matcher.match_template(
        source_data=_encode_bgr(_source_with(panel_red=False)),
        template_data=_encode_bgr(_make_panel(with_red_line=True)),
        threshold=0.8,
        check_color=False,
    )

    assert result.status == "success"
    assert len(result.matches) == 1
    match = result.matches[0]
    assert match.confidence >= 0.8  # 命中 confidence 仍返回灰度分
    assert abs(match.bbox.x - 90) <= 2
    assert abs(match.bbox.y - 80) <= 2
    assert result.not_found_reason is None
    assert result.best_color_confidence is None


def test_check_color_false_still_requires_gray_threshold(matcher: ImageMatcher):
    """关闭颜色关只跳过颜色，灰度阈值照常生效；未命中原因只可能是 below_threshold。"""
    template = _make_panel(with_red_line=True)
    source = np.random.default_rng(42).integers(0, 255, (220, 320, 3), dtype=np.uint8)

    result = matcher.match_template(
        source_data=_encode_bgr(source),
        template_data=_encode_bgr(template),
        threshold=0.99,
        check_color=False,
    )

    assert result.matches == []
    assert result.not_found_reason == "below_threshold"
    assert result.best_confidence is not None and result.best_confidence < 0.99
    assert result.best_color_confidence is None


def test_match_all_check_color_false_returns_color_mismatched_targets(matcher: ImageMatcher):
    """多目标：关闭颜色关后，颜色不符的干扰目标也作为命中返回。"""
    template = _make_panel(with_red_line=True)
    source = np.ones((300, 400, 3), dtype=np.uint8) * 245
    source[40:100, 40:180] = _make_panel(with_red_line=True)
    source[160:220, 200:340] = _make_panel(with_red_line=False)

    result = matcher.match_all(
        source_data=_encode_bgr(source),
        template_data=_encode_bgr(template),
        threshold=0.8,
        check_color=False,
    )

    assert result.status == "success"
    assert sorted(abs(m.bbox.x - x) <= 2 for m, x in zip(result.matches, (40, 200))) == [True, True]
    assert {m.bbox.y for m in result.matches} == {40, 160}


def test_check_color_defaults_to_on(matcher: ImageMatcher):
    """不传 check_color 保持原行为：颜色不符的候选被颜色关淘汰。"""
    result = matcher.match_template(
        source_data=_encode_bgr(_source_with(panel_red=False)),
        template_data=_encode_bgr(_make_panel(with_red_line=True)),
        threshold=0.8,
    )

    assert result.matches == []
    assert result.not_found_reason == "color_check_failed"
    assert result.best_color_confidence is not None


def test_generic_match_forwards_check_color(matcher: ImageMatcher):
    """match() 通用入口按 multi_target 分流时同样透传开关。"""
    source = _encode_bgr(_source_with(panel_red=False))
    template = _encode_bgr(_make_panel(with_red_line=True))

    single = matcher.match(source, template, threshold=0.8, multi_target=False, check_color=False)
    multi = matcher.match(source, template, threshold=0.8, multi_target=True, check_color=False)
    gated = matcher.match(source, template, threshold=0.8, multi_target=False)

    assert len(single.matches) == 1
    assert len(multi.matches) == 1
    assert gated.matches == []


def test_image_match_route_passes_check_color_to_matcher():
    """HTTP 层：/image/match 的 check_color 原样传给匹配器，缺省为 True。"""
    with patch("ocr_service.api.routes.get_image_matcher") as mocked:
        mocked.return_value.match.return_value = ImageMatchResult(status="success", matches=[])

        asyncio.run(image_match(ImageMatchRequest(source_image="a", template_image="b", check_color=False)))
        asyncio.run(image_match(ImageMatchRequest(source_image="a", template_image="b")))

    calls = mocked.return_value.match.call_args_list
    assert calls[0].kwargs["check_color"] is False
    assert calls[1].kwargs["check_color"] is True


def test_image_match_near_text_route_passes_check_color_to_matcher():
    """HTTP 层：/image/match_near_text 的 check_color 原样传给匹配器，缺省为 True。"""
    text_block = TextBlock(
        text="密码", confidence=0.99,
        bbox=[[0, 0], [40, 0], [40, 20], [0, 20]], center=Point(x=20, y=10),
    )
    match = MatchResult(confidence=0.95, bbox=BoundingBox(x=100, y=100, width=20, height=20), center=Point(x=110, y=110))
    with (
        patch("ocr_service.api.routes.get_ocr_engine") as engine,
        patch("ocr_service.api.routes.get_image_matcher") as mocked,
    ):
        engine.return_value.recognize.return_value = SimpleNamespace(
            status="success", texts=[text_block], duration_ms=1, error=None
        )
        mocked.return_value.match.return_value = ImageMatchResult(status="success", matches=[match])

        asyncio.run(image_match_near_text(
            TextNearImageRequest(image="a", target_image="b", filter_text="密码", check_color=False)
        ))
        asyncio.run(image_match_near_text(TextNearImageRequest(image="a", target_image="b", filter_text="密码")))

    calls = mocked.return_value.match.call_args_list
    assert calls[0].kwargs["check_color"] is False
    assert calls[1].kwargs["check_color"] is True
