import json
import math
import os
import random
import numpy as np
import torch

from PIL import Image, ImageDraw, ImageFont

CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"

BLANK = 0

C2I = {c: i for i, c in enumerate(CHARS)}
I2C = {i: c for c, i in C2I.items()}

V = len(CHARS) + 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FONTS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/calibri.ttf"
]

def rand_word(rng):
    return "".join(
        rng.choice(CHARS)
        for _ in range(rng.randint(2,8))
    )

def render(word, rng, H=32, W=128):

    font = ImageFont.truetype(
        rng.choice(FONTS),
        rng.randint(24, 36)
    )

    bg = rng.randint(0, 255)

    fg = (
        bg
        + rng.choice([-1, 1]) * rng.randint(90, 160)
    ) % 256

    big = Image.new("L", (400, 80), bg)

    d = ImageDraw.Draw(big)

    d.text((10, 10), word, fill=fg, font=font)

    x0, y0, x1, y1 = d.textbbox(
        (10, 10), word, font=font
    )

    crop = big.crop((
        max(x0 - 3, 0),
        max(y0 - 3, 0),
        x1 + 3,
        y1 + 3
    ))

    s = min(
        H / crop.height,
        W / crop.width
    )

    crop = crop.resize((
        max(1, int(crop.width * s)),
        max(1, int(crop.height * s))
    ))

    out = Image.new("L", (W, H), bg)

    out.paste(
        crop,
        (0, (H - crop.height) // 2)
    )

    return np.asarray(out, dtype=np.float32) / 255.0


def make_set(n, seed, device=DEVICE):

    rng = random.Random(seed)

    words = [rand_word(rng) for _ in range(n)]

    # PIL rendering: CPU
    imgs = np.stack([
        render(w, rng) for w in words
    ])

    # Convert to PyTorch Tensor
    imgs = torch.from_numpy(imgs).unsqueeze(1)

    # GPU processing
    imgs = imgs.to(device)

    # Add Gaussian noise on GPU
    noise = torch.randn_like(imgs) * 0.025

    imgs = torch.clamp(imgs + noise, 0.0, 1.0)

    return imgs, words


# ===== ANH NHIEU CHU: vi tri ngau nhien, nam ngang / dung / cheo =====

def random_angle(rng):
    kind = rng.choice(["ngang", "dung", "cheo"])
    if kind == "ngang":
        return 0
    if kind == "dung":
        return rng.choice([-90, 90])
    return rng.choice([-1, 1]) * rng.randint(15, 70)


def render_scene(rng, H=512, W=512, n_words=(8, 14), gap=6):
    """Tra ve (anh float32 (H,W) trong 0..1, danh sach nhan).
    Moi nhan: {"text", "angle" (do, nguoc chieu kim dong ho), "polygon" (4 goc x,y)}."""
    bg = rng.randint(0, 255)
    canvas = Image.new("L", (W, H), bg)
    used = np.zeros((H, W), dtype=bool)      # vung da co chu
    labels = []
    target = rng.randint(*n_words)

    for _ in range(target * 30):             # so lan thu toi da
        if len(labels) == target:
            break

        word = rand_word(rng)
        font = ImageFont.truetype(rng.choice(FONTS), rng.randint(24, 36))
        angle = random_angle(rng)
        fg = (bg + rng.choice([-1, 1]) * rng.randint(90, 160)) % 256

        # Ve chu len mat na rieng roi moi xoay
        x0, y0, x1, y1 = font.getbbox(word)
        tw, th = x1 - x0, y1 - y0
        mask = Image.new("L", (tw + 4, th + 4), 0)
        ImageDraw.Draw(mask).text((2 - x0, 2 - y0), word, fill=255, font=font)
        rot = mask.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        rw, rh = rot.size
        if rw > W or rh > H:
            continue

        px, py = rng.randint(0, W - rw), rng.randint(0, H - rh)

        # 4 goc cua khung chu sau khi xoay
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        polygon = []
        for dx, dy in [(-tw / 2, -th / 2), (tw / 2, -th / 2), (tw / 2, th / 2), (-tw / 2, th / 2)]:
            polygon.append([
                round(px + rw / 2 + dx * c + dy * s, 1),
                round(py + rh / 2 - dx * s + dy * c, 1),
            ])

        # Bo qua neu khung chu de len chu da dat
        area = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(area)
        d.polygon([tuple(p) for p in polygon], fill=1)
        d.line([tuple(p) for p in polygon + polygon[:1]], fill=1, width=2 * gap)
        area = np.asarray(area, dtype=bool)
        if (area & used).any():
            continue

        used |= area
        canvas.paste(fg, (px, py), rot)
        labels.append({"text": word, "angle": angle, "polygon": polygon})

    return np.asarray(canvas, dtype=np.float32) / 255.0, labels


def make_scene_set(n, seed, device=DEVICE):
    """Giong make_set nhung moi anh chua nhieu chu. imgs: (n,1,H,W)."""
    rng = random.Random(seed)
    scenes = [render_scene(rng) for _ in range(n)]

    imgs = torch.from_numpy(np.stack([a for a, _ in scenes])).unsqueeze(1).to(device)
    imgs = torch.clamp(imgs + torch.randn_like(imgs) * 0.025, 0.0, 1.0)

    return imgs, [labels for _, labels in scenes]


def save_samples(folder="anh_gia", n=5, seed=42):
    os.makedirs(folder, exist_ok=True)
    imgs, all_labels = make_scene_set(n, seed)

    info = {}
    for i in range(n):
        name = f"anh_{i + 1:02d}.png"
        arr = (imgs[i, 0].cpu().numpy() * 255).astype("uint8")
        Image.fromarray(arr).save(os.path.join(folder, name))
        info[name] = all_labels[i]

    with open(os.path.join(folder, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Da luu {n} anh va labels.json vao folder: {folder}")


if __name__ == "__main__":

    print("Device:", DEVICE)

    train_imgs, train_words = make_set(
        n=10000,
        seed=42
    )

    print("Image shape:", train_imgs.shape)
    print("Image device:", train_imgs.device)
    print("Number of labels:", len(train_words))

    # --- In mot vi du anh: luu ra file, hien thi, va in nhan dung cua no
    arr = (train_imgs[0, 0].cpu().numpy() * 255).astype("uint8")     # (32,128), 0..1 -> 0..255
    example = Image.fromarray(arr).resize((128 * 4, 32 * 4), Image.Resampling.NEAREST)   # phong to x4 cho de nhin
    example.save("sample_data.png")
    print("Nhan cua anh vi du:", train_words[0])
    print("Da luu anh vi du: sample_data.png")
    example.show()

    # --- 5 anh mau nhieu chu
    save_samples("anh_gia", n=5)