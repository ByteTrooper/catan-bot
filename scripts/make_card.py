#!/usr/bin/env python3
"""Draw the numbers table as a phone-readable data card (1200x1200)."""
from PIL import Image, ImageDraw, ImageFont

W = H = 1200
BG = (13, 17, 23)
FG = (230, 237, 243)
DIM = (139, 148, 158)
LINE = (48, 54, 61)
GOOD = (52, 211, 153)

BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

f_title = ImageFont.truetype(BOLD, 62)
f_sub = ImageFont.truetype(REG, 30)
f_head = ImageFont.truetype(BOLD, 27)
f_row = ImageFont.truetype(BOLD, 33)
f_num = ImageFont.truetype(MONO, 40)
f_foot = ImageFont.truetype(REG, 26)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

d.text((70, 64), "Catan bot, one CPU", font=f_title, fill=FG)
d.text((70, 142), "no GPU, 1 vCPU, 1 GB RAM, Catanatron simulator", font=f_sub, fill=DIM)

x0, x1, x2 = 70, 690, 930
y = 250
d.text((x0, y), "4-player, seats rotated", font=f_head, fill=DIM)
d.text((x1, y), "vs 3 random", font=f_head, fill=DIM)
d.text((x2, y), "+ AlphaBeta", font=f_head, fill=DIM)
y += 46
d.line([(70, y), (W - 70, y)], fill=LINE, width=3)

rows = [
    ("random", "25%", "0%", None),
    ("WeightedRandom", "46%", "-", None),
    ("AlphaBeta (built in)", "100%", "64%", None),
    ("my clone, imitation", "92.5%", "10.6%", None),
    ("clone + 1-ply search", "100%", "35.8%", GOOD),
    ("same, 8 candidates", "100%", "36.3%", GOOD),
]
y += 26
for name, a, b, color in rows:
    d.text((x0, y), name, font=f_row, fill=FG if not color else color)
    d.text((x1, y - 6), a, font=f_num, fill=FG if not color else color)
    d.text((x2, y - 6), b, font=f_num, fill=FG if not color else color)
    y += 82
    d.line([(70, y - 18), (W - 70, y - 18)], fill=LINE, width=1)

y += 6
d.text((70, y), "imitation on unseen expert games", font=f_head, fill=DIM)
y += 44
d.text((70, y), "55.3%", font=f_num, fill=FG)
d.text((300, y), "->", font=f_num, fill=DIM)
d.text((430, y), "87.4%", font=f_num, fill=GOOD)
d.text((640, y + 8), "after one DAgger round", font=f_sub, fill=DIM)

d.text((70, y + 96), "Imitation accuracy is not playing strength.", font=f_row, fill=FG)
d.text((70, y + 142), "AlphaBeta takes the other 64% of the games it shares with my bot.",
       font=f_foot, fill=DIM)
d.text((70, H - 96), "371 expert games, 900+ evaluation games, every number measured",
       font=f_foot, fill=DIM)


img.save("/workspace/catan-bot/card_numbers.png")
print("saved", img.size)
