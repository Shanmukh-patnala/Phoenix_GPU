#!/usr/bin/env python3
"""Usage: python3 demo/render.py image.png   (run from the package root, after building the sim)"""
import sys, math, subprocess
from PIL import Image, ImageFilter, ImageChops
src = Image.open(sys.argv[1]).convert("RGB")
W, H = 640, round(640*src.height/src.width); H = min(H, 480); top = (480-H)//2
small = src.resize((W, H), Image.LANCZOS)
def s16(v): return v & 0xFFFF
def xy(x, y): return (s16(y) << 16) | s16(x)
def run(name, cmds):
    open(f"out/{name}.cmd", "w").write("".join(f"{a:04x} {d:08x}\n" for a, d in cmds))
    subprocess.run(["./build/img/sim", f"+cmds=out/{name}.cmd", f"+out=out/{name}.ppm"], check=True)
    im = Image.open(f"out/{name}.ppm").convert("RGB"); im.save(f"out/phoenix_{name}.png"); return im
black = (0x78, 0xFF000000)

# 2D: one GPU POINT per pixel
c = [black]
for y in range(H):
    for x in range(W):
        r, g, b = small.getpixel((x, y))
        c += [(0x20, xy(x, y+top)), (0x38, 0xFF000000 | r << 16 | g << 8 | b), (0x110, 1)]
out = run("2d", c)
diff = ImageChops.difference(out.crop((0, top, W, top+H)), small).getbbox()
print("2D check:", "pixel-exact" if diff is None else f"MISMATCH {diff}")

# 3D: relief mesh, depth taken from brightness, rotated and perspective-projected
NX, NY, DEPTH = 160, 90, 90
col = small.resize((NX, NY), Image.BOX)
hgt = src.convert("L").resize((NX+1, NY+1), Image.BOX).filter(ImageFilter.GaussianBlur(1.5))
def vert(i, j): return (round(-320 + 640*i/NX), round(-180 + 360*j/NY), -round(hgt.getpixel((i, j))*DEPTH/255))
ay, ax = math.radians(32), math.radians(-10)
cy, sy, cx, sx = math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)
m = [cy, 0, sy, 0,   sx*sy, cx, -sx*cy, 0,   -cx*sy, sx, cx*cy, 700]
c = [black, (0x94, 1), (0x80, xy(600, 600)), (0x84, xy(320, 240))]   # z on, texture/light off
for k, v in enumerate(m):
    c.append((0xA0 + 4*k, s16(v if k % 4 == 3 else round(v*256))))
def tri(p, rgb):
    r, g, b = rgb
    w = [(0x38, 0xFF000000 | r << 16 | g << 8 | b)]
    for n, (x, y, z) in enumerate(p):
        w += [(0x20 + 8*n, xy(x, y)), (0x24 + 8*n, s16(z))]
    return w + [(0x5C, 0)]
for j in range(NY):
    for i in range(NX):
        rgb = col.getpixel((i, j))
        a, b_, d, e = vert(i, j), vert(i+1, j), vert(i, j+1), vert(i+1, j+1)
        c += tri((a, b_, d), rgb) + tri((b_, e, d), rgb)
run("3d", c)
