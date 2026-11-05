"""白屏扫码订单解析：规则与 STM32 的 ParseOrder 相同，并给出蓝色/浅蓝色的回包编号映射。"""
import runtime_config

ORDER_LENGTH = 15
# 订单中的物料编号与视觉对象编号相同（1..6）；环号 1..3，每轮三个环号各出现一次。
_RING_FULL_MASK = 0b1110
_BLUE_ID = runtime_config.COLOR_TASK_IDS[runtime_config.COLOR_NAMES.index("BLUE")]
_LIGHT_BLUE_ID = runtime_config.COLOR_TASK_IDS[runtime_config.COLOR_NAMES.index("LIGHT BLUE")]


def parse_order(text):
    """解析 ddd+ddd+ddd+ddd（两轮，每轮三个物料编号加三个环号）。合法返回六个物料编号，否则返回 None。"""
    if not text or len(text) != ORDER_LENGTH or not text.isascii():
        return None
    if text[3] != "+" or text[7] != "+" or text[11] != "+":
        return None
    items = []
    for base in (0, 8):
        round_items = text[base:base + 3]
        round_rings = text[base + 4:base + 7]
        if not all("1" <= ch <= "6" for ch in round_items):
            return None
        if not all("1" <= ch <= "3" for ch in round_rings):
            return None
        if len(set(round_items)) != 3:
            return None
        ring_mask = 0
        for ch in round_rings:
            ring_mask |= 1 << int(ch)
        if ring_mask != _RING_FULL_MASK:
            return None
        items.extend(int(ch) for ch in round_items)
    return tuple(items)


def blue_remap_target(items):
    """订单只含蓝色或浅蓝色之一时，返回它的对象编号（两种颜色都统一成它）；同时含有或都不含时返回 None。"""
    has_blue = _BLUE_ID in items
    has_light_blue = _LIGHT_BLUE_ID in items
    if has_blue == has_light_blue:
        return None
    return _BLUE_ID if has_blue else _LIGHT_BLUE_ID


def remap_targets(targets, remap_id):
    """把蓝色与浅蓝色的对象编号改为 remap_id，坐标不变；remap_id 为 None 时原样返回。"""
    if remap_id is None:
        return targets
    return [
        (remap_id if item_id in (_BLUE_ID, _LIGHT_BLUE_ID) else item_id, x_px, y_px)
        for item_id, x_px, y_px in targets
    ]
