# pad.py  — 简易手写板 → 保存为 28x28 灰度 BMP
# 用法：python pad.py
# 操作：左键绘制；滚轮调整笔粗；S=保存；C=清空；Esc=退出

import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import time
import os

CANVAS_SIZE = 280      # 画布像素（大尺寸便于手写，后续缩放到28）
BG_COLOR    = "black"  # 黑底白字（贴近MNIST）
FG_COLOR    = "white"
INIT_THICK  = 18       # 初始笔粗

SAVE_NAME   = "digit.bmp"   # 默认保存名
SAVE_DIR    = "."           # 保存目录

class PadApp:
    def __init__(self, root):
        self.root = root
        root.title("MNIST Handwriting Pad (S=Save, C=Clear, MouseWheel=Pen Width)")
        self.brush = INIT_THICK

        # 画布（Tk可视）+ 同步一张PIL图用于高质量保存
        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack()
        self.img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)  # 黑=0
        self.draw = ImageDraw.Draw(self.img)

        # 事件绑定
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        self.canvas.bind("<MouseWheel>", self.on_wheel)       # Windows 滚轮
        self.canvas.bind("<Button-4>", self.on_wheel_linux)   # Linux 上滚轮↑
        self.canvas.bind("<Button-5>", self.on_wheel_linux)   # Linux 上滚轮↓

        root.bind("<Key-s>", self.save_key)
        root.bind("<Key-S>", self.save_key)
        root.bind("<Key-c>", self.clear_key)
        root.bind("<Key-C>", self.clear_key)
        root.bind("<Escape>", lambda e: root.quit())

        # 提示
        self.status = tk.Label(root, text=f"Pen: {self.brush}px  |  S=Save  C=Clear  Esc=Quit")
        self.status.pack()

        self.last = None  # 上一次坐标

    def paint(self, event):
        x, y = event.x, event.y
        if self.last is None:
            self.last = (x, y)
        # 画线（Tk）
        self.canvas.create_line(self.last[0], self.last[1], x, y, fill=FG_COLOR, width=self.brush, capstyle=tk.ROUND, smooth=True)
        # 画线（PIL）
        self.draw.line([self.last, (x, y)], fill=255, width=self.brush, joint="curve")
        self.last = (x, y)

    def on_wheel(self, event):
        # Windows: event.delta 正/负（120步进）
        self.brush = max(1, min(60, self.brush + (1 if event.delta > 0 else -1)))
        self.status.config(text=f"Pen: {self.brush}px  |  S=Save  C=Clear  Esc=Quit")

    def on_wheel_linux(self, event):
        # Linux: Button-4 ↑, Button-5 ↓
        if event.num == 4:
            self.brush = min(60, self.brush + 1)
        elif event.num == 5:
            self.brush = max(1, self.brush - 1)
        self.status.config(text=f"Pen: {self.brush}px  |  S=Save  C=Clear  Esc=Quit")

    def clear_key(self, event=None):
        self.canvas.delete("all")
        self.img.paste(0)  # 全黑
        self.status.config(text=f"Cleared. Pen: {self.brush}px")

    def save_key(self, event=None):
        out = self.to_mnist_28x28(self.img)
        # 确保 8bpp BMP：模式 'L'
        ts_name = time.strftime("digit-%Y%m%d-%H%M%S.bmp")
        out_path = os.path.join(SAVE_DIR, SAVE_NAME)  # 也可以换成 ts_name 批量保存
        out.save(out_path, format="BMP")
        self.status.config(text=f"Saved: {out_path}")
        messagebox.showinfo("Saved", f"Saved to:\n{os.path.abspath(out_path)}")

    @staticmethod
    def to_mnist_28x28(imgL: Image.Image) -> Image.Image:
        """
        将大画布图像转换为 MNIST 风格：裁剪前景→等比缩放到 ~20x20 → 粘贴到 28x28 中心（质心对齐）。
        输入/输出：L 模式，黑底白字。
        """
        # 1) 前景阈值，找到手写区域 bbox
        arr = np.array(imgL, dtype=np.uint8)
        # 设阈：>10 视为前景（白）
        ys, xs = np.where(arr > 10)
        if len(xs) == 0 or len(ys) == 0:
            # 没写东西，直接返回 28x28 全黑
            return Image.new("L", (28, 28), color=0)

        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        cropped = imgL.crop((x0, y0, x1 + 1, y1 + 1))

        # 2) 等比缩放，最长边缩放到 20（MNIST 常见做法：前景约 20px）
        w, h = cropped.size
        if w > h:
            new_w = 20
            new_h = max(1, int(round(h * (20.0 / w))))
        else:
            new_h = 20
            new_w = max(1, int(round(w * (20.0 / h))))
        resized = cropped.resize((new_w, new_h), Image.BILINEAR)

        # 3) 粘贴到 28x28 画布
        canvas = Image.new("L", (28, 28), color=0)
        # 先居中放置
        off_x = (28 - new_w) // 2
        off_y = (28 - new_h) // 2
        canvas.paste(resized, (off_x, off_y))

        # 4) 用“质心”再微调一次（近似 MNIST 中心化）
        a = np.array(canvas, dtype=np.float32) / 255.0
        # 将像素作为权重求质心
        ys2, xs2 = np.mgrid[0:28, 0:28]
        mass = a.sum() + 1e-6
        cy = (a * ys2).sum() / mass
        cx = (a * xs2).sum() / mass
        # 目标中心设为 (14,14)
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        canvas = ImageOps.expand(canvas, border=max(2, abs(shift_x), abs(shift_y)), fill=0)
        canvas = canvas.transform(
            canvas.size,
            Image.AFFINE,
            (1, 0, -shift_x, 0, 1, -shift_y),
            resample=Image.NEAREST
        )
        canvas = canvas.crop((0, 0, 28, 28))
        return canvas

if __name__ == "__main__":
    root = tk.Tk()
    app = PadApp(root)
    root.mainloop()
