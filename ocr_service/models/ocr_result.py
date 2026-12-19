"""
OCR 结果模型。
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any


def remove_spaces(text: str) -> str:
    """移除文本中的所有空格（包括半角和全角空格）。

    Args:
        text: 原始文本

    Returns:
        移除空格后的文本
    """
    # 移除半角空格和全角空格
    return text.replace(" ", "").replace("　", "")


@dataclass
class Point:
    """坐标点。"""

    x: int
    y: int


@dataclass
class TextBlock:
    """识别到的文字块。"""

    text: str
    confidence: float
    bbox: list[list[int]]  # 四角坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    center: Point


# 同行判定参数（sort_by_line）：相邻两块中心 y 差 ≤ LINE_GAP_RATIO × 两块较小字高 视为同行。
# 小字取下限 LINE_GAP_MIN（避免容差过紧把同一行拆开），大字取上限 LINE_GAP_MAX（沿用原固定阈值）。
LINE_GAP_RATIO = 0.9
LINE_GAP_MIN = 12
LINE_GAP_MAX = 30
# 单行中心 y 总跨度上限 = max(LINE_SPREAD_MIN, LINE_SPREAD_RATIO × 字高)：
# 链式判定允许逐块下漂，用总跨度兜底，避免一路漂移把多行串成一行。
LINE_SPREAD_RATIO = 3.0
LINE_SPREAD_MIN = 36


def _block_height(block: TextBlock) -> int:
    """文字块高度（像素）：bbox 四个角点的 y 跨度；bbox 缺失或非法时返回 0。"""
    ys = [point[1] for point in block.bbox if len(point) >= 2]
    if not ys:
        return 0
    return max(ys) - min(ys)


def _same_line_gap(height: int) -> float:
    """相邻两块视为同行所允许的中心 y 差（按较小字高自适应，带上下限）。"""
    return min(max(LINE_GAP_RATIO * height, LINE_GAP_MIN), LINE_GAP_MAX)


def sort_by_line(texts: List[TextBlock]) -> List[TextBlock]:
    """按行重排文字块：行间从上到下，行内从左到右。

    先按中心 y 排序，再逐块归行：与当前行上一个块的中心 y 差不超过同行容差
    （_same_line_gap，按两块较小字高自适应）且归入后行内总跨度不超上限，即归入当前行，
    否则另起一行；行内按中心 x 排列。

    不以行首块为锚点、也不用固定 30px：同一行的块允许逐个下漂（如工具栏里
    「图标+文字」按钮与纯文字按钮的中心能差 30px 以上），不会因为离行首超过阈值
    被踢到下一行；小字密集文本则按字高收紧容差，行距小于 30px 的相邻行不再被并成一行。
    """
    if len(texts) <= 1:
        return list(texts)

    sorted_by_y = sorted(texts, key=lambda t: (t.center.y, t.center.x))
    lines: List[List[TextBlock]] = []
    for block in sorted_by_y:
        if lines:
            current = lines[-1]
            prev = current[-1]
            ref_height = min(_block_height(prev), _block_height(block))
            spread_cap = max(LINE_SPREAD_RATIO * ref_height, LINE_SPREAD_MIN)
            # 按中心 y 升序处理，行首即当前行 y 最小的块
            if (
                block.center.y - prev.center.y <= _same_line_gap(ref_height)
                and block.center.y - current[0].center.y <= spread_cap
            ):
                current.append(block)
                continue
        lines.append([block])

    result: List[TextBlock] = []
    for line in lines:
        result.extend(sorted(line, key=lambda t: t.center.x))
    return result


@dataclass
class OCRResult:
    """OCR 识别结果。"""

    status: str
    texts: list[TextBlock] = field(default_factory=list)
    duration_ms: int = 0
    error: Optional[str] = None

    @staticmethod
    def parse_from_paddleocr(
        ocr_result: Any,
        confidence_threshold: float = 0.0,
        scale: float = 1.0,
    ) -> List[TextBlock]:
        """解析 PaddleOCR 3.x 结果为 TextBlock 列表。

        Args:
            ocr_result: PaddleOCR predict() 返回的结果
            confidence_threshold: 置信度阈值
            scale: 图像缩放比例，用于还原坐标

        Returns:
            List[TextBlock]: 识别到的文字块列表
        """
        texts = []
        if not ocr_result:
            return texts

        for result_item in ocr_result:
            # PaddleOCR 3.x 返回 Result 对象或字典
            rec_texts = result_item.rec_texts if hasattr(result_item, 'rec_texts') else result_item.get('rec_texts', [])
            rec_scores = result_item.rec_scores if hasattr(result_item, 'rec_scores') else result_item.get('rec_scores', [])
            rec_boxes = result_item.rec_boxes if hasattr(result_item, 'rec_boxes') else result_item.get('rec_boxes', [])

            for i, text in enumerate(rec_texts):
                if not text:
                    continue
                confidence = rec_scores[i] if i < len(rec_scores) else 0.0

                if confidence < confidence_threshold:
                    continue

                # 将矩形框 [x_min, y_min, x_max, y_max] 转换为 4 点坐标
                if i < len(rec_boxes):
                    box = rec_boxes[i]
                    bbox = [
                        [int(box[0]), int(box[1])],  # 左上
                        [int(box[2]), int(box[1])],  # 右上
                        [int(box[2]), int(box[3])],  # 右下
                        [int(box[0]), int(box[3])],  # 左下
                    ]
                else:
                    bbox = [[0, 0], [100, 0], [100, 50], [0, 50]]

                # 计算中心点
                x_coords = [p[0] for p in bbox]
                y_coords = [p[1] for p in bbox]
                center_x = sum(x_coords) // 4
                center_y = sum(y_coords) // 4

                # 如果图像被缩放，还原坐标
                if scale < 1.0:
                    center_x = int(center_x / scale)
                    center_y = int(center_y / scale)
                    bbox = [[int(p[0] / scale), int(p[1] / scale)] for p in bbox]

                text_block = TextBlock(
                    text=remove_spaces(text),  # 移除空格
                    confidence=confidence,
                    bbox=bbox,
                    center=Point(x=center_x, y=center_y),
                )
                texts.append(text_block)

        return sort_by_line(texts)