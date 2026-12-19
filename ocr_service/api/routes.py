"""
API 路由定义。
"""

import asyncio
import logging
import math
import re

from fastapi import APIRouter, HTTPException

from ocr_service import __version__
from ocr_service.api.schemas import (
    HealthResponse,
    ImageMatchRequest,
    ImageMatchResponse,
    OCRRequest,
    OCRResponse,
    OCRTextRequest,
    OCRTextResponse,
    TextNearImageRequest,
    TextNearImageResponse,
    TextBlockModel,
    PointModel,
    BoundingBoxModel,
    MatchItemModel,
    OCRInfoItem,
)
from ocr_service.core.ocr_engine import get_ocr_engine
from ocr_service.core.image_matcher import get_image_matcher
from ocr_service.models.ocr_result import remove_spaces
from ocr_service.text_replacer import get_replace_stats

logger = logging.getLogger(__name__)

router = APIRouter()


def parse_filter_text(filter_text: str) -> tuple[str, str]:
    """
    解析 filter_text，支持正则表达式格式。

    Args:
        filter_text: 过滤文本，支持 "reg_xxx" 格式表示正则表达式

    Returns:
        (match_mode, pattern): match_mode 为 "regex" 或 "exact"，pattern 为匹配模式
    """
    if filter_text.startswith("reg_"):
        return ("regex", filter_text[4:])  # 去掉 "reg_" 前缀
    return ("exact", filter_text)


def filter_texts(texts: list, filter_text: str) -> list:
    """
    根据 filter_text 过滤文字块。

    Args:
        texts: 文字块列表
        filter_text: 过滤文本，支持 "reg_xxx" 格式表示正则表达式

    Returns:
        过滤后的文字块列表
    """
    match_mode, pattern = parse_filter_text(filter_text)
    # 移除空格进行比较
    pattern_normalized = remove_spaces(pattern)

    if match_mode == "regex":
        try:
            regex = re.compile(pattern)
            return [t for t in texts if regex.search(remove_spaces(t.text))]
        except re.error:
            # 正则表达式无效，回退到包含匹配
            return [t for t in texts if pattern_normalized in remove_spaces(t.text)]
    else:
        # 精确匹配优先：先找完全相等，与 get_coord_by_text 行为一致
        exact_matches = [t for t in texts if remove_spaces(t.text) == pattern_normalized]
        if exact_matches:
            return exact_matches
        # 无精确匹配时降级为包含匹配
        return [t for t in texts if pattern_normalized in remove_spaces(t.text)]


# ==================== OCR 接口 ====================

@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    健康检查。

    Returns:
        HealthResponse: 服务状态，含替换配置诊断信息（规则数/上次应用时间）。
    """
    stats = get_replace_stats()
    return HealthResponse(
        status="healthy",
        version=__version__,
        replace_rules=stats["rules"],
        replace_config_updated_at=stats["updated_at"],
    )


@router.post("/ocr/get_ocr_infos", response_model=OCRResponse, tags=["OCR"])
async def get_ocr_infos(request: OCRRequest):
    """
    文字识别。

    识别图片中的所有文字，返回文字内容和坐标。

    Args:
        request: OCR 请求，包含 Base64 编码的图像。

    Returns:
        OCRResponse: 识别结果，包含文字列表和坐标。
    """
    engine = get_ocr_engine()

    # 构建自定义 OCR 参数 (PaddleOCR 3.3 兼容)
    custom_params = None
    if any([request.text_det_thresh, request.text_det_box_thresh,
            request.text_det_unclip_ratio, request.text_rec_score_thresh]):
        custom_params = {}
        if request.text_det_thresh is not None:
            custom_params["text_det_thresh"] = request.text_det_thresh
        if request.text_det_box_thresh is not None:
            custom_params["text_det_box_thresh"] = request.text_det_box_thresh
        if request.text_det_unclip_ratio is not None:
            custom_params["text_det_unclip_ratio"] = request.text_det_unclip_ratio
        if request.text_rec_score_thresh is not None:
            custom_params["text_rec_score_thresh"] = request.text_rec_score_thresh

    result = await asyncio.to_thread(
        engine.recognize,
        image_data=request.image,
        lang=request.lang,
        confidence_threshold=request.confidence_threshold,
        preprocess_mode=request.preprocess_mode.value,
        ocr_preset=request.ocr_preset.value,
        custom_ocr_params=custom_params,
    )

    # 过滤文字
    texts = result.texts
    if request.filter_text:
        texts = filter_texts(texts, request.filter_text)

    # 构建 ocr_info（返回所有识别结果，方便排查）
    ocr_info = [
        OCRInfoItem(text=t.text, center=PointModel(x=t.center.x, y=t.center.y))
        for t in result.texts
    ]

    return OCRResponse(
        status=result.status,
        texts=[
            TextBlockModel(
                text=t.text,
                confidence=t.confidence,
                bbox=t.bbox,
                center=PointModel(x=t.center.x, y=t.center.y),
            )
            for t in texts
        ],
        coords=[
            PointModel(x=t.center.x, y=t.center.y)
            for t in texts
        ],
        ocr_info=ocr_info,
        duration_ms=result.duration_ms,
        error=result.error,
    )


@router.post("/ocr/get_coord_by_text", response_model=OCRResponse, tags=["OCR"])
async def ocr_get_coord_by_text(request: OCRRequest):
    """
    查找指定文字。

    在图片中查找指定的文字，返回匹配的文字和坐标。
    返回所有匹配结果，texts 按顺序 [1,2,...]，coords 为对应的中心点坐标 [(x1,y1),(x2,y2),...]

    filter_text 支持格式：
    - 普通文本：直接进行包含匹配
    - 正则表达式：以 "reg_" 开头，如 "reg_雨[大中小]" 表示匹配 "雨大"、"雨中"、"雨小"

    Args:
        request: OCR 请求，filter_text 为必填字段。

    Returns:
        OCRResponse: 匹配结果，包含 texts 和 coords 字段。
    """
    if not request.filter_text:
        raise HTTPException(status_code=400, detail="filter_text is required")

    engine = get_ocr_engine()
    match_mode, pattern = parse_filter_text(request.filter_text)

    # 先识别所有文字（异步执行，不阻塞事件循环）
    result = await asyncio.to_thread(
        engine.recognize,
        image_data=request.image,
        confidence_threshold=request.confidence_threshold,
        preprocess_mode=request.preprocess_mode.value,
        ocr_preset=request.ocr_preset.value,
    )

    # 构建 ocr_info（返回所有识别结果，方便排查）
    all_ocr_info = [
        OCRInfoItem(text=t.text, center=PointModel(x=t.center.x, y=t.center.y))
        for t in result.texts
    ]

    if result.status != "success":
        logger.error(f"[OCR] engine error: {result.error}")
        return OCRResponse(
            status="error",
            texts=[],
            coords=[],
            ocr_info=all_ocr_info,
            duration_ms=result.duration_ms,
            error=result.error,
        )

    if not result.texts:
        logger.info(f"[OCR] no text recognized: filter_text=\"{request.filter_text}\" recognized=0")
        return OCRResponse(
            status="success",
            texts=[],
            coords=[],
            ocr_info=all_ocr_info,
            duration_ms=result.duration_ms,
            not_found_reason="no_text_recognized",
        )

    # 根据 match_mode 过滤
    if match_mode == "regex":
        try:
            regex = re.compile(pattern)
            text_blocks = [t for t in result.texts if regex.search(remove_spaces(t.text))]
        except re.error:
            pattern_normalized = remove_spaces(pattern)
            text_blocks = [t for t in result.texts if pattern_normalized in remove_spaces(t.text)]
    else:
        # 普通模式：包含匹配
        pattern_normalized = remove_spaces(pattern)
        # 精确匹配优先：先找完全相等
        exact_matches = [t for t in result.texts if remove_spaces(t.text) == pattern_normalized]
        if exact_matches:
            text_blocks = exact_matches
        else:
            # 包含匹配
            text_blocks = [t for t in result.texts if pattern_normalized in remove_spaces(t.text)]

    duration_ms = result.duration_ms

    if not text_blocks:
        logger.info(
            f"[OCR] text not found: filter_text=\"{request.filter_text}\" "
            f"recognized={len(all_ocr_info)}"
        )
        return OCRResponse(
            status="success",
            texts=[],
            coords=[],
            ocr_info=all_ocr_info,
            duration_ms=duration_ms,
            not_found_reason="text_not_found",
        )

    return OCRResponse(
        status="success",
        texts=[
            TextBlockModel(
                text=tb.text,
                confidence=tb.confidence,
                bbox=tb.bbox,
                center=PointModel(x=tb.center.x, y=tb.center.y),
            )
            for tb in text_blocks
        ],
        coords=[
            PointModel(x=tb.center.x, y=tb.center.y)
            for tb in text_blocks
        ],
        ocr_info=all_ocr_info,
        duration_ms=duration_ms,
    )


@router.post("/ocr/get_ocr_texts", response_model=OCRTextResponse, tags=["OCR"])
async def ocr_text(request: OCRTextRequest):
    """
    获取图片中的所有文本。

    识别图片中的所有文字，返回拼接后的纯文本字符串。

    Args:
        request: OCR 文本请求，包含 Base64 编码的图像。

    Returns:
        OCRTextResponse: 拼接后的文本字符串。
    """
    engine = get_ocr_engine()
    result = await asyncio.to_thread(
        engine.recognize,
        image_data=request.image,
        lang=request.lang,
        confidence_threshold=request.confidence_threshold,
        preprocess_mode=request.preprocess_mode.value,
        ocr_preset=request.ocr_preset.value,
    )

    if result.status != "success":
        return OCRTextResponse(
            status=result.status,
            text="",
            ocr_info=[],
            duration_ms=result.duration_ms,
            error=result.error,
        )

    # 拼接文本
    text = request.separator.join(t.text for t in result.texts)

    # 构建 ocr_info（不含置信度）
    ocr_info = [
        OCRInfoItem(text=t.text, center=PointModel(x=t.center.x, y=t.center.y))
        for t in result.texts
    ]

    return OCRTextResponse(
        status="success",
        text=text,
        ocr_info=ocr_info,
        duration_ms=result.duration_ms,
    )


# ==================== 图像匹配接口 ====================

@router.post("/image/match", response_model=ImageMatchResponse, tags=["Image"])
async def image_match(request: ImageMatchRequest):
    """
    图像匹配。

    在源图像中查找模板图像的位置。

    Args:
        request: 匹配请求。

    Returns:
        ImageMatchResponse: 匹配结果，包含坐标和置信度。
    """
    matcher = get_image_matcher()
    result = matcher.match(
        source_data=request.source_image,
        template_data=request.template_image,
        threshold=request.confidence_threshold,
        method=request.method,
        multi_target=request.multi_target,
        check_color=request.check_color,
    )

    return ImageMatchResponse(
        status=result.status,
        matches=[
            MatchItemModel(
                confidence=m.confidence,
                bbox=BoundingBoxModel(
                    x=m.bbox.x,
                    y=m.bbox.y,
                    width=m.bbox.width,
                    height=m.bbox.height,
                ),
                center=PointModel(x=m.center.x, y=m.center.y),
            )
            for m in result.matches
        ],
        coords=[
            PointModel(x=m.center.x, y=m.center.y)
            for m in result.matches
        ],
        duration_ms=result.duration_ms,
        error=result.error,
        not_found_reason=result.not_found_reason,
        best_confidence=result.best_confidence,
        best_color_confidence=getattr(result, "best_color_confidence", None),
    )


@router.post("/image/match_near_text", response_model=TextNearImageResponse, tags=["Image"])
async def image_match_near_text(request: TextNearImageRequest):
    """
    查找文本附近最近的图片。

    在源图像中查找目标文字位置，然后查找距离文字最近的模板图像位置。

    Args:
        request: 匹配请求。

    Returns:
        TextNearImageResponse: 匹配结果，包含文字位置、图片位置和距离。
    """
    import time
    start_time = time.time()

    # 1. 先识别所有文字
    filter_text = request.filter_text
    if filter_text.startswith("reg_"):
        match_mode = "regex"
        target_text = filter_text[4:]  # 去掉 reg_ 前缀
    else:
        match_mode = "exact"
        target_text = filter_text

    engine = get_ocr_engine()
    result = await asyncio.to_thread(
        engine.recognize,
        image_data=request.image,
        confidence_threshold=0.0,
    )

    # 构建 ocr_info（返回所有识别结果，方便排查）
    all_ocr_info = [
        OCRInfoItem(text=t.text, center=PointModel(x=t.center.x, y=t.center.y))
        for t in result.texts
    ]

    if result.status != "success":
        return TextNearImageResponse(
            status="error",
            text_position=None,
            match=None,
            coords=[],
            ocr_info=all_ocr_info,
            distance=None,
            error=result.error,
            duration_ms=int((time.time() - start_time) * 1000),
        )

    # 2. 在识别结果中查找目标文字
    text_block = None
    if result.status == "success" and result.texts:
        target_normalized = remove_spaces(target_text)
        if match_mode == "regex":
            try:
                regex = re.compile(target_text)
                for t in result.texts:
                    if regex.search(remove_spaces(t.text)):
                        text_block = t
                        break
            except re.error:
                for t in result.texts:
                    if target_normalized in remove_spaces(t.text):
                        text_block = t
                        break
        else:
            # 精确匹配优先
            for t in result.texts:
                if remove_spaces(t.text) == target_normalized:
                    text_block = t
                    break
            if text_block is None:
                for t in result.texts:
                    if target_normalized in remove_spaces(t.text):
                        text_block = t
                        break

    if text_block is None:
        return TextNearImageResponse(
            status="success",
            text_position=None,
            match=None,
            coords=[],
            ocr_info=all_ocr_info,
            distance=None,
            not_found_reason="text_not_found",
            duration_ms=int((time.time() - start_time) * 1000),
        )

    text_center = text_block.center

    # 3. 查找所有模板图片位置
    matcher = get_image_matcher()
    match_result = matcher.match(
        source_data=request.image,
        template_data=request.target_image,
        threshold=request.confidence_threshold,
        method=request.method,
        multi_target=True,
        check_color=request.check_color,
    )

    if match_result.status != "success":
        return TextNearImageResponse(
            status="error",
            text_position=PointModel(x=text_center.x, y=text_center.y),
            match=None,
            coords=[],
            ocr_info=all_ocr_info,
            distance=None,
            error=match_result.error,
            duration_ms=int((time.time() - start_time) * 1000),
        )

    if not match_result.matches:
        return TextNearImageResponse(
            status="success",
            text_position=PointModel(x=text_center.x, y=text_center.y),
            match=None,
            coords=[],
            ocr_info=all_ocr_info,
            distance=None,
            not_found_reason=match_result.not_found_reason or "template_not_matched",
            best_confidence=match_result.best_confidence,
            best_color_confidence=getattr(match_result, "best_color_confidence", None),
            duration_ms=int((time.time() - start_time) * 1000),
        )

    # 4. 计算每个匹配图片与文字的距离，找到最近的
    def calc_distance(m):
        return math.sqrt((m.center.x - text_center.x) ** 2 + (m.center.y - text_center.y) ** 2)

    # 过滤超出最大距离的匹配
    valid_matches = [
        m for m in match_result.matches
        if calc_distance(m) <= request.max_distance
    ]

    if not valid_matches:
        nearest = min(calc_distance(m) for m in match_result.matches)
        return TextNearImageResponse(
            status="success",
            text_position=PointModel(x=text_center.x, y=text_center.y),
            match=None,
            coords=[],
            ocr_info=all_ocr_info,
            distance=None,
            not_found_reason="distance_exceeded",
            nearest_distance=float(nearest),
            duration_ms=int((time.time() - start_time) * 1000),
        )

    # 找到距离最近的匹配
    nearest_match = min(valid_matches, key=calc_distance)
    distance = int(calc_distance(nearest_match))

    return TextNearImageResponse(
        status="success",
        text_position=PointModel(x=text_center.x, y=text_center.y),
        match=MatchItemModel(
            confidence=nearest_match.confidence,
            bbox=BoundingBoxModel(
                x=nearest_match.bbox.x,
                y=nearest_match.bbox.y,
                width=nearest_match.bbox.width,
                height=nearest_match.bbox.height,
            ),
            center=PointModel(x=nearest_match.center.x, y=nearest_match.center.y),
        ),
        coords=[PointModel(x=nearest_match.center.x, y=nearest_match.center.y)],
        ocr_info=all_ocr_info,
        distance=distance,
        duration_ms=int((time.time() - start_time) * 1000),
    )
