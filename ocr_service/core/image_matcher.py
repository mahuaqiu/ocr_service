"""
图像匹配引擎。

基于 OpenCV 实现模板匹配和特征匹配。
模板匹配采用「灰度关 + 颜色关」两道独立关卡：
1) 灰度 TM_CCOEFF_NORMED 定位候选；
2) 候选区域与模板各自转 Lab 并高斯平滑后，按极大色差像素占比线性打分过滤
   （候选区域再做半像素对齐，窗口挪了半个像素不算颜色不同）。
两关都过阈值才命中，命中 confidence 返回灰度分。
调用方传 check_color=False 可关闭颜色关，只用灰度相似度判定。
"""

import logging
import time
from typing import Optional

import cv2
import numpy as np

from ocr_service.config import ServiceConfig, get_config
from ocr_service.models.match_result import (
    BoundingBox,
    ImageMatchResult,
    MatchResult,
    Point,
)
from ocr_service.utils.image_utils import decode_image

logger = logging.getLogger(__name__)


class ImageMatcher:
    """
    图像匹配引擎。

    支持精确模板匹配和特征匹配（缩放/旋转场景）。

    Attributes:
        config: 服务配置。
    """

    def __init__(self, config: Optional[ServiceConfig] = None):
        """
        初始化图像匹配引擎。

        Args:
            config: 服务配置，默认使用全局配置。
        """
        self.config = config or get_config()

    # 颜色关参数：极大色差 ΔE 门槛（平滑后的 ΔE）；frac 到该比例时 color 归零（1%→0.85，2%→0.70）
    # 逐像素比时是 30；平滑会把差异幅度整体压低一点，提到 35：压缩差异下不误拒（正样本最低 0.99），
    # 红斜线负样本最高 0.42，深灰线 / 深灰字这类只差亮度的差异仍能拦住
    COLOR_DE_THRESHOLD: int = 35
    COLOR_FRAC_ALPHA: float = 1.0 / 15
    # 比色前对 Lab 做高斯平滑的核大小（奇数）：抹平两张截图压缩链路不同带来的逐像素差异。
    # 5 偏紧（饱和色图标在亚像素偏移下仍会误拒），7 能兼顾；再大红线这类细差异会被冲淡
    COLOR_SMOOTH_KERNEL: int = 7
    # 半像素对齐：候选区域按 ±0.5px 平移后再比，取超限比例最小的一次。
    # 窗口挪了半个像素时边缘会错位，这只是亮度/色度边缘的位置差，不是颜色不同
    COLOR_SUBPIXEL_ALIGN: bool = True

    @staticmethod
    def _score_from_frac(frac: float) -> float:
        """超限像素占比 → 颜色分：线性，frac 到 COLOR_FRAC_ALPHA 时归零（1%→0.85，2%→0.70）。"""
        return max(0.0, 1.0 - frac / ImageMatcher.COLOR_FRAC_ALPHA)

    @classmethod
    def _color_score(cls, patch: np.ndarray, template: np.ndarray) -> tuple[float, float]:
        """
        计算候选区域与模板的颜色相似度（极大色差像素占比线性打分）。

        两张图各自转 Lab（L 保持 OpenCV 的 0..255 刻度，亮度差与线上一视同仁）并做
        COLOR_SMOOTH_KERNEL 高斯平滑后逐像素算 ΔE，
        统计 ΔE > COLOR_DE_THRESHOLD 的像素占比 frac，
        再线性打分 color = max(0, 1 - frac / COLOR_FRAC_ALPHA)。
        - 先平滑：模板常从报告截图抠出（PIL 再压一次 JPEG，色度 4:2:0），运行时截图走
          另一条编码链路（如 sidecar 4:4:4）。两边压缩方式不同，差异零散落在彩色边缘的
          单个像素上，逐像素比会把它们算成颜色不同；平滑后这些差异相互抵消，
          而真正的颜色差异（红斜线、图标变色）是一整片，平滑后仍然超限。
        - 半像素对齐（COLOR_SUBPIXEL_ALIGN）：候选区域再按 ±0.5px 平移各比一次，取最小的 frac。
        - 代价：1px 细线、笔画只有 1px 的小字这类极细差异会被平滑冲淡到门槛以下，不再计入。

        Args:
            patch: 大图裁出的候选区域（BGR）。
            template: 模板图像（BGR）。

        Returns:
            tuple[float, float]: (color_score, frac)。color_score ∈ [0,1]，frac ∈ [0,1]。
        """
        if patch.shape[:2] != template.shape[:2]:
            return 0.0, 1.0
        if patch.size == 0 or template.size == 0:
            return 0.0, 1.0

        kernel = (cls.COLOR_SMOOTH_KERNEL, cls.COLOR_SMOOTH_KERNEL)
        template_lab = cv2.GaussianBlur(cv2.cvtColor(template, cv2.COLOR_BGR2LAB).astype(np.float32), kernel, 0)
        offsets = [(0.0, 0.0)]
        if cls.COLOR_SUBPIXEL_ALIGN:
            offsets = [(dx, dy) for dx in (-0.5, 0.0, 0.5) for dy in (-0.5, 0.0, 0.5)]
        frac = 1.0
        for dx, dy in offsets:
            candidate = patch if (dx == 0 and dy == 0) else cls._shift_subpixel(patch, dx, dy)
            patch_lab = cv2.GaussianBlur(cv2.cvtColor(candidate, cv2.COLOR_BGR2LAB).astype(np.float32), kernel, 0)
            de = np.sqrt(np.sum((patch_lab - template_lab) ** 2, axis=2))
            frac = min(frac, float((de > cls.COLOR_DE_THRESHOLD).mean()))
        return cls._score_from_frac(frac), frac

    @staticmethod
    def _shift_subpixel(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """按亚像素平移图像（双线性插值），边界复制填充。"""
        h, w = image.shape[:2]
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _verify_candidate(
        self,
        source: np.ndarray,
        template: np.ndarray,
        x: int,
        y: int,
        gray_score: float,
        threshold: float,
        check_color: bool = True,
    ) -> tuple[Optional[MatchResult], Optional[float]]:
        """
        对灰度关通过的候选做颜色关二次校验。

        两道关卡：
        - 灰度关已在外层通过（gray_score >= threshold）；
        - 颜色关：color_score >= threshold 才通过。
        命中时 confidence 返回灰度分（兼容调用方「相似度」语义）。
        check_color=False 时跳过颜色关：灰度关通过即命中，不计算颜色分。

        Args:
            source: 源图像（BGR）。
            template: 模板图像（BGR）。
            x: 候选左上角 x。
            y: 候选左上角 y。
            gray_score: 灰度匹配分数（第1关分数）。
            threshold: 两关共同门槛。
            check_color: 是否执行颜色关。

        Returns:
            tuple[Optional[MatchResult], Optional[float]]: 匹配结果与颜色分；
                候选区域无效时颜色分为 None；关闭颜色关时颜色分为 None。
        """
        h, w = template.shape[:2]
        patch = source[y : y + h, x : x + w]
        if patch.shape[0] != h or patch.shape[1] != w:
            return None, None

        if not check_color:
            logger.info(
                f"[MATCH] color check skipped (check_color=False): "
                f"gray={gray_score:.4f} @ ({x},{y}) thr={threshold}"
            )
            return MatchResult(
                confidence=float(gray_score),
                bbox=BoundingBox(x=int(x), y=int(y), width=w, height=h),
                center=Point(x=int(x) + w // 2, y=int(y) + h // 2),
            ), None

        color_score, frac = self._color_score(patch, template)
        passed = color_score >= threshold
        if passed:
            logger.info(
                f"[MATCH] color pass: {color_score:.4f} frac={frac:.4f} "
                f"@ ({x},{y}) (de>{self.COLOR_DE_THRESHOLD}, k={self.COLOR_SMOOTH_KERNEL}, "
                f"a={self.COLOR_FRAC_ALPHA:.4f}, thr={threshold})"
            )
            return MatchResult(
                confidence=float(gray_score),
                bbox=BoundingBox(x=int(x), y=int(y), width=w, height=h),
                center=Point(x=int(x) + w // 2, y=int(y) + h // 2),
            ), color_score
        logger.info(
            f"[MATCH] color fail: {color_score:.4f} frac={frac:.4f} < thr={threshold} "
            f"@ ({x},{y}) (de>{self.COLOR_DE_THRESHOLD}, k={self.COLOR_SMOOTH_KERNEL})"
        )
        return None, color_score

    def match_template(
        self,
        source_data: bytes | str,
        template_data: bytes | str,
        threshold: Optional[float] = None,
        check_color: bool = True,
    ) -> ImageMatchResult:
        """
        精确模板匹配。

        流程：灰度关定位 → 颜色关二次校验，两关都过才命中。

        Args:
            source_data: 源图像（大图）。
            template_data: 模板图像（小图）。
            threshold: 两关共同阈值，默认使用配置中的阈值。
            check_color: 是否执行颜色关，False 时只按灰度相似度判定。

        Returns:
            ImageMatchResult: 匹配结果。
        """
        start_time = time.time()
        threshold = threshold or self.config.default_match_threshold

        try:
            source = decode_image(source_data)
            template = decode_image(template_data)

            logger.info(
                f"[MATCH] start src={source.shape[1]}x{source.shape[0]} "
                f"tpl={template.shape[1]}x{template.shape[0]} thr={threshold} multi=False "
                f"color={'on' if check_color else 'off'}"
            )

            # template 任一边大于 source：无匹配
            if template.shape[0] > source.shape[0] or template.shape[1] > source.shape[1]:
                logger.warning(
                    f"[MATCH] template larger than source: "
                    f"tpl={template.shape[:2]} src={source.shape[:2]}"
                )
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=int((time.time() - start_time) * 1000),
                    not_found_reason="template_not_matched",
                )

            source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

            result = cv2.matchTemplate(source_gray, template_gray, cv2.TM_CCOEFF_NORMED)
            _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
            gray_score = float(max_val)

            matches = []
            best_color_confidence = None
            if gray_score >= threshold:
                logger.info(
                    f"[MATCH] gray pass: {gray_score:.4f} @ ({max_loc[0]},{max_loc[1]}) gate={threshold}"
                )
                verified, color_score = self._verify_candidate(
                    source=source,
                    template=template,
                    x=max_loc[0],
                    y=max_loc[1],
                    gray_score=gray_score,
                    threshold=threshold,
                    check_color=check_color,
                )
                best_color_confidence = color_score
                if verified is not None:
                    matches.append(verified)
            else:
                logger.info(
                    f"[MATCH] gray fail: {gray_score:.4f} < thr={threshold} @ ({max_loc[0]},{max_loc[1]})"
                )

            duration_ms = int((time.time() - start_time) * 1000)
            if not matches:
                reason = "below_threshold" if gray_score < threshold else "color_check_failed"
                logger.info(
                    f"[MATCH] done hits=0 reason={reason} "
                    f"best={gray_score:.4f} thr={threshold} duration_ms={duration_ms}"
                )
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=duration_ms,
                    not_found_reason=reason,
                    best_confidence=round(gray_score, 4),
                    best_color_confidence=(
                        round(best_color_confidence, 4)
                        if best_color_confidence is not None else None
                    ),
                )
            logger.info(
                f"[MATCH] done hits={len(matches)} duration_ms={duration_ms}"
                + (
                    f" | hit gray={matches[0].confidence:.4f} bbox=({matches[0].bbox.x},{matches[0].bbox.y},{matches[0].bbox.width},{matches[0].bbox.height})"
                    if matches
                    else ""
                )
            )
            return ImageMatchResult(
                status="success", matches=matches, duration_ms=duration_ms
            )

        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            logger.exception(f"[MATCH] error duration_ms={duration_ms}")
            return ImageMatchResult(
                status="error", matches=[], duration_ms=duration_ms, error=str(e)
            )

    def match_all(
        self,
        source_data: bytes | str,
        template_data: bytes | str,
        threshold: Optional[float] = None,
        check_color: bool = True,
    ) -> ImageMatchResult:
        """
        多目标模板匹配。

        在源图像中查找所有匹配的模板位置。
        流程：灰度关（>=阈值的位置）→ 非极大值抑制 → 颜色关二次校验。

        Args:
            source_data: 源图像（大图）。
            template_data: 模板图像（小图）。
            threshold: 两关共同阈值。
            check_color: 是否执行颜色关，False 时只按灰度相似度判定。

        Returns:
            ImageMatchResult: 匹配结果（可能包含多个匹配）。
        """
        start_time = time.time()
        threshold = threshold or self.config.default_match_threshold

        try:
            source = decode_image(source_data)
            template = decode_image(template_data)

            logger.info(
                f"[MATCH] start src={source.shape[1]}x{source.shape[0]} "
                f"tpl={template.shape[1]}x{template.shape[0]} thr={threshold} multi=True "
                f"color={'on' if check_color else 'off'}"
            )

            if template.shape[0] > source.shape[0] or template.shape[1] > source.shape[1]:
                logger.warning(
                    f"[MATCH] template larger than source: "
                    f"tpl={template.shape[:2]} src={source.shape[:2]}"
                )
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=int((time.time() - start_time) * 1000),
                    not_found_reason="template_not_matched",
                )

            source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

            result = cv2.matchTemplate(source_gray, template_gray, cv2.TM_CCOEFF_NORMED)

            h, w = template_gray.shape
            locations = np.where(result >= threshold)
            rectangles = []
            for pt in zip(*locations[::-1]):
                rectangles.append([pt[0], pt[1], w, h, result[pt[1], pt[0]]])

            logger.info(
                f"[MATCH] gray candidates: {len(rectangles)} (>=thr={threshold})"
            )

            # 非极大值抑制
            picked = []
            if rectangles:
                # 按位置排序（从上到下、从左到右）
                rectangles.sort(key=lambda x: (x[1], x[0]))
                for rect in rectangles:
                    x, y, rw, rh, conf = rect
                    overlap = False
                    for p in picked:
                        px, py, pw, ph, _ = p
                        x1 = max(x, px)
                        y1 = max(y, py)
                        x2 = min(x + rw, px + pw)
                        y2 = min(y + rh, py + ph)
                        if x1 < x2 and y1 < y2:
                            overlap = True
                            break
                    if not overlap:
                        picked.append(rect)

            logger.info(f"[MATCH] nms picked: {len(picked)}")

            matches = []
            color_scores = []
            for rect in picked:
                x, y, _rw, _rh, conf = rect
                verified, color_score = self._verify_candidate(
                    source=source,
                    template=template,
                    x=int(x),
                    y=int(y),
                    gray_score=float(conf),
                    threshold=threshold,
                    check_color=check_color,
                )
                if color_score is not None:
                    color_scores.append(color_score)
                if verified is not None:
                    matches.append(verified)

            duration_ms = int((time.time() - start_time) * 1000)
            if not matches:
                best = float(np.max(result)) if result.size else 0.0
                reason = "color_check_failed" if rectangles else "below_threshold"
                logger.info(
                    f"[MATCH] done hits=0 reason={reason} "
                    f"best={best:.4f} thr={threshold} duration_ms={duration_ms}"
                )
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=duration_ms,
                    not_found_reason=reason,
                    best_confidence=round(best, 4),
                    best_color_confidence=(
                        round(max(color_scores), 4) if color_scores else None
                    ),
                )
            logger.info(f"[MATCH] done hits={len(matches)} duration_ms={duration_ms}")
            return ImageMatchResult(
                status="success", matches=matches, duration_ms=duration_ms
            )

        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            logger.exception(f"[MATCH] error duration_ms={duration_ms}")
            return ImageMatchResult(
                status="error", matches=[], duration_ms=duration_ms, error=str(e)
            )

    def match_feature(
        self,
        source_data: bytes | str,
        template_data: bytes | str,
        threshold: Optional[float] = None,
    ) -> ImageMatchResult:
        """
        特征匹配（SIFT）。

        支持缩放和旋转场景。

        Args:
            source_data: 源图像（大图）。
            template_data: 模板图像（小图）。
            threshold: 匹配阈值。

        Returns:
            ImageMatchResult: 匹配结果。
        """
        start_time = time.time()
        threshold = threshold or self.config.default_match_threshold

        try:
            # 解码图像
            source = decode_image(source_data)
            template = decode_image(template_data)

            # 转换为灰度图
            source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

            # 创建 SIFT 检测器
            sift = cv2.SIFT_create()

            # 检测关键点和描述子
            kp1, des1 = sift.detectAndCompute(template_gray, None)
            kp2, des2 = sift.detectAndCompute(source_gray, None)

            if des1 is None or des2 is None:
                duration_ms = int((time.time() - start_time) * 1000)
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=duration_ms,
                    not_found_reason="below_threshold",
                )

            # 使用 FLANN 匹配器
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            matches = flann.knnMatch(des1, des2, k=2)

            # 应用 Lowe's ratio test 筛选好的匹配
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

            result_matches = []
            # 仅在进入单应性分支后被赋值；未进入时最终返回用 None 兜底
            confidence = None

            # 需要至少 4 个好的匹配点才能计算单应性矩阵
            if len(good_matches) >= 4:
                # 获取匹配点坐标
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(
                    -1, 1, 2
                )
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(
                    -1, 1, 2
                )

                # 计算单应性矩阵
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

                if M is not None:
                    # 获取模板图像的角点
                    h, w = template_gray.shape
                    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(
                        -1, 1, 2
                    )

                    # 变换到源图像坐标系
                    dst = cv2.perspectiveTransform(pts, M)

                    # 计算边界框
                    x_coords = dst[:, 0, 0]
                    y_coords = dst[:, 0, 1]
                    x_min, x_max = int(x_coords.min()), int(x_coords.max())
                    y_min, y_max = int(y_coords.min()), int(y_coords.max())

                    # 计算置信度（基于内点比例）
                    confidence = len(good_matches) / max(len(matches), 1)

                    if confidence >= threshold:
                        result_matches.append(
                            MatchResult(
                                confidence=confidence,
                                bbox=BoundingBox(
                                    x=x_min,
                                    y=y_min,
                                    width=x_max - x_min,
                                    height=y_max - y_min,
                                ),
                                center=Point(
                                    x=(x_min + x_max) // 2,
                                    y=(y_min + y_max) // 2,
                                ),
                            )
                        )

            duration_ms = int((time.time() - start_time) * 1000)
            if not result_matches:
                return ImageMatchResult(
                    status="success",
                    matches=[],
                    duration_ms=duration_ms,
                    not_found_reason="below_threshold",
                    best_confidence=round(confidence, 4) if confidence is not None else None,
                )
            return ImageMatchResult(
                status="success",
                matches=result_matches,
                duration_ms=duration_ms,
            )

        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            return ImageMatchResult(
                status="error",
                matches=[],
                duration_ms=duration_ms,
                error=str(e),
            )

    def match(
        self,
        source_data: bytes | str,
        template_data: bytes | str,
        threshold: Optional[float] = None,
        method: Optional[str] = None,
        multi_target: bool = False,
        check_color: bool = True,
    ) -> ImageMatchResult:
        """
        通用匹配方法。

        Args:
            source_data: 源图像（大图）。
            template_data: 模板图像（小图）。
            threshold: 匹配阈值。
            method: 匹配方法，支持 template（精确）和 feature（特征）。
            multi_target: 是否多目标匹配。
            check_color: 模板匹配是否执行颜色关，False 时只按灰度相似度判定。

        Returns:
            ImageMatchResult: 匹配结果。
        """
        method = method or self.config.default_match_method

        if method == "feature":
            # 特征匹配在灰度图上做，本身没有颜色关
            return self.match_feature(source_data, template_data, threshold)
        elif multi_target:
            return self.match_all(source_data, template_data, threshold, check_color=check_color)
        else:
            return self.match_template(source_data, template_data, threshold, check_color=check_color)


# 全局匹配器实例
_matcher: Optional[ImageMatcher] = None


def get_image_matcher() -> ImageMatcher:
    """获取全局图像匹配器实例。"""
    global _matcher
    if _matcher is None:
        _matcher = ImageMatcher()
    return _matcher
