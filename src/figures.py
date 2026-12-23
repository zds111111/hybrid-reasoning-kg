# -*- coding: utf-8 -*-
"""零依赖 PNG 绘图（标准库 zlib + struct 手写 PNG 编码器）。

课程项目要求完全可复现、无第三方依赖，因此不使用 matplotlib；
生成的是无内嵌文字的学术柱状/折线图，颜色图例在论文图注中说明。
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import List, Sequence, Tuple

PALETTE = [(59, 130, 246), (249, 115, 22), (16, 185, 129),
           (168, 85, 247), (236, 72, 153), (100, 116, 139)]
BG = (250, 250, 252)
GRID = (222, 226, 232)
AXIS = (120, 128, 140)


class Canvas:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.buf = bytearray([c for px in [BG] for c in px] * (w * h))

    def px(self, x: int, y: int, color: Tuple[int, int, int]) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(color)

    def rect(self, x0: int, y0: int, x1: int, y1: int,
             color: Tuple[int, int, int]) -> None:
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                self.px(x, y, color)

    def line(self, x0: int, y0: int, x1: int, y1: int,
             color: Tuple[int, int, int]) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            x = round(x0 + (x1 - x0) * i / steps)
            y = round(y0 + (y1 - y0) * i / steps)
            self.px(x, y, color)
            self.px(x, y + 1, color)

    def save(self, path: str) -> None:
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type none
            raw.extend(self.buf[y * self.w * 3:(y + 1) * self.w * 3])

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png)


def grouped_bars(path: str, groups: Sequence[Sequence[float]], series: int = 3,
                 width: int = 720, height: int = 360) -> None:
    """groups[i][j] = 第 i 组第 j 条序列的值（0~1）。"""
    cv = Canvas(width, height)
    left, right, top, bottom = 60, 20, 20, 40
    pw, ph = width - left - right, height - top - bottom
    for i in range(0, 11):
        y = top + int(ph * i / 10)
        cv.line(left, y, width - right, y, GRID)
    cv.line(left, top, left, height - bottom, AXIS)
    cv.line(left, height - bottom, width - right, height - bottom, AXIS)
    n = len(groups)
    if not n:
        cv.save(path)
        return
    slot = pw / n
    bw = max(3, int(slot * 0.72 / max(1, series)))
    for i, vals in enumerate(groups):
        gx = left + slot * i + slot * 0.14
        for j, v in enumerate(vals[:series]):
            bh = int(ph * max(0.0, min(1.0, v)))
            x0 = int(gx + j * bw)
            cv.rect(x0, top + ph - bh, x0 + bw - 2, top + ph, PALETTE[j % len(PALETTE)])
    cv.save(path)


def lines_chart(path: str, lines: Sequence[Sequence[float]], width: int = 720,
                height: int = 360) -> None:
    cv = Canvas(width, height)
    left, right, top, bottom = 60, 20, 20, 40
    pw, ph = width - left - right, height - top - bottom
    for i in range(0, 11):
        y = top + int(ph * i / 10)
        cv.line(left, y, width - right, y, GRID)
    cv.line(left, top, left, height - bottom, AXIS)
    cv.line(left, height - bottom, width - right, height - bottom, AXIS)
    for li, vals in enumerate(lines):
        if len(vals) < 2:
            continue
        col = PALETTE[li % len(PALETTE)]
        pts = [(int(left + pw * i / (len(vals) - 1)),
                int(top + ph * (1 - max(0.0, min(1.0, v))))) for i, v in enumerate(vals)]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            cv.line(x0, y0, x1, y1, col)
        for x, y in pts:
            cv.rect(x - 3, y - 3, x + 3, y + 3, col)
    cv.save(path)
