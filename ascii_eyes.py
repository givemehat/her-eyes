import os
import pygame
import cv2
import numpy as np

# ---------- REEL EDITION SETTINGS ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(BASE_DIR, "her_eyes.mp4")

COLS = 150                   # sharp detail showing eyes, bindi, brows & face contour
FONT_SIZE = 12
RENDER_FPS = 60              # silky-smooth 60 FPS display
SPEED = 0.60                 # slow, dreamy blink & subtle movement
INTRO_SEC = 4.0              # cinematic reveal duration
CONTRAST_GAMMA = 1.18        # keeps shadows deep black while highlights pop
CLAHE_BLEND = 0.28           # gently reveals the shadowed eye without washing out blacks
SCANLINE_ALPHA = 0           # clean, crisp characters (set 15-25 for film scanlines)
BG = (0, 0, 0)
RAMP = " .:-=+*#%@"
HIDE_BLACKOUTS = True

# Color presets (cycle with C key): (name, saturation, tint_rgb)
COLOR_MODES = [
    ("Crisp Silver-Skin",   0.28, (245, 242, 238)),
    ("Pure Monochrome",     0.00, (255, 255, 255)),
    ("Natural Color",       0.55, (255, 248, 242)),
    ("Warm Amber",          0.15, (255, 218, 175)),
]
# -------------------------------------------


def find_box(path):
    cap = cv2.VideoCapture(path)
    y0 = x0 = 10 ** 9
    y1 = x1 = 0
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if n % 20 == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            ys, xs = np.where(g > 12)
            if len(ys):
                y0, y1 = min(y0, ys.min()), max(y1, ys.max())
                x0, x1 = min(x0, xs.min()), max(x1, xs.max())
        n += 1
    cap.release()
    return y0, y1 + 1, x0, x1 + 1


def build_reveal_map(rows, cols):
    """Center-out + organic noise reveal order for cinematic intro."""
    rng = np.random.default_rng(7)
    yy = np.linspace(-1.0, 1.0, rows)[:, None]
    xx = np.linspace(-1.0, 1.0, cols)[None, :]
    radial = np.sqrt((xx * 0.75) ** 2 + yy ** 2)
    radial = radial / max(radial.max(), 1e-5)
    noise = rng.random((rows, cols))
    order = 0.40 * radial + 0.60 * noise
    order = (order - order.min()) / max(order.max() - order.min(), 1e-5)
    return order.astype(np.float32)


def load_frames(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video not found: {path}")

    y0, y1, x0, x1 = find_box(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Unable to open video. Check the video file.")

    rows = int(COLS * (y1 - y0) / (x1 - x0) * 0.5)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))

    raw_gray, raw_rgb, bright = [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        crop = f[y0:y1, x0:x1]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        g_clahe = clahe.apply(g)
        g_mix = cv2.addWeighted(g, 1.0 - CLAHE_BLEND, g_clahe, CLAHE_BLEND, 0)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        bright.append(g.mean())

        small_g = cv2.resize(g_mix, (COLS, rows), interpolation=cv2.INTER_AREA)
        small_rgb = cv2.resize(rgb, (COLS, rows), interpolation=cv2.INTER_AREA)
        raw_gray.append(small_g.astype(np.float32))
        raw_rgb.append(small_rgb.astype(np.float32))

    cap.release()
    if not raw_gray:
        raise ValueError("No video frames were loaded.")

    dark = np.array(bright) < np.median(bright) * 0.4
    good_g = [r for r, d in zip(raw_gray, dark) if not d]
    good_rgb = [r for r, d in zip(raw_rgb, dark) if not d]

    lo, hi = np.percentile(np.stack(good_g), 4), np.percentile(np.stack(good_g), 98)
    col_hi = max(float(np.percentile(np.stack(good_rgb), 98)), 1.0)

    gray_frames, rgb_frames = [], []
    last_g, last_rgb = None, None

    for g, rgb, is_dark in zip(raw_gray, raw_rgb, dark):
        if HIDE_BLACKOUTS and is_dark and last_g is not None:
            gray_frames.append(last_g)
            rgb_frames.append(last_rgb)
            continue

        norm_g = np.clip((g - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        norm_g = np.power(norm_g, CONTRAST_GAMMA)

        norm_rgb = np.clip(rgb / col_hi, 0.0, 1.0)
        norm_rgb = np.power(norm_rgb, CONTRAST_GAMMA)

        last_g = norm_g.astype(np.float32)
        last_rgb = norm_rgb.astype(np.float32)
        gray_frames.append(last_g)
        rgb_frames.append(last_rgb)

    return gray_frames, rgb_frames, fps, rows


def main():
    pygame.init()
    gray_frames, rgb_frames, src_fps, rows = load_frames(VIDEO)
    n_frames = len(gray_frames)

    font = pygame.font.SysFont("menlo,consolas,dejavusansmono", FONT_SIZE)
    hud_font = pygame.font.SysFont("menlo,consolas,dejavusansmono", 12)
    cw, ch = font.size("M")[0], font.get_linesize()
    win_w, win_h = COLS * cw, rows * ch

    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("ASCII Eyes")

    scanlines = None
    if SCANLINE_ALPHA > 0:
        scanlines = pygame.Surface((win_w, win_h), pygame.SRCALPHA)
        for y in range(0, win_h, 2):
            pygame.draw.line(scanlines, (0, 0, 0, SCANLINE_ALPHA), (0, y), (win_w, y))

    reveal_map = build_reveal_map(rows, COLS)
    rng = np.random.default_rng(42)

    glyph_cache = {}
    def get_glyph(ch_idx, col_tuple):
        key = (ch_idx, col_tuple)
        g = glyph_cache.get(key)
        if g is None:
            g = font.render(RAMP[ch_idx], True, col_tuple)
            glyph_cache[key] = g
        return g

    paused = False
    fullscreen = False
    show_hud = False
    mode_idx = 0
    speed = SPEED

    clock = pygame.time.Clock()
    elapsed_ms = 0
    last_tick = pygame.time.get_ticks()
    running = True

    while running:
        now = pygame.time.get_ticks()
        dt = now - last_tick
        last_tick = now
        if not paused:
            elapsed_ms += dt

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    elapsed_ms = 0
                elif e.key == pygame.K_c:
                    mode_idx = (mode_idx + 1) % len(COLOR_MODES)
                    glyph_cache.clear()
                elif e.key == pygame.K_h:
                    show_hud = not show_hud
                elif e.key == pygame.K_UP:
                    speed = min(2.0, round(speed + 0.1, 2))
                elif e.key == pygame.K_DOWN:
                    speed = max(0.2, round(speed - 0.1, 2))
                elif e.key == pygame.K_f:
                    fullscreen = not fullscreen
                    flags = (pygame.FULLSCREEN | pygame.SCALED) if fullscreen else 0
                    screen = pygame.display.set_mode((win_w, win_h), flags)

        t = elapsed_ms / 1000.0
        reveal = min(1.0, t / INTRO_SEC)

        # Temporal frame interpolation for silky-smooth slow blinking
        pos = (t * src_fps * speed) % n_frames
        i0 = int(pos) % n_frames
        i1 = (i0 + 1) % n_frames
        alpha = pos - int(pos)

        g_blend = (1.0 - alpha) * gray_frames[i0] + alpha * gray_frames[i1]
        rgb_blend = (1.0 - alpha) * rgb_frames[i0] + alpha * rgb_frames[i1]

        mode_name, sat, tint = COLOR_MODES[mode_idx]
        tint_arr = np.array(tint, dtype=np.float32) / 255.0

        char_idx = np.clip((g_blend * (len(RAMP) - 1)).astype(np.int32), 0, len(RAMP) - 1)
        if sat > 0.0:
            col_f = ((1.0 - sat) * (g_blend[..., None] * tint_arr) + sat * rgb_blend) * 255.0
        else:
            col_f = (g_blend[..., None] * tint_arr) * 255.0
        quant_col = (np.clip(col_f, 0, 255).astype(np.uint8) // 8) * 8

        visible = reveal_map <= reveal
        edge_mask = visible & (reveal_map > max(0.0, reveal - 0.08)) & (reveal < 1.0)
        if np.any(edge_mask):
            shimmer = rng.integers(1, len(RAMP), size=(rows, COLS))
            char_idx = np.where(edge_mask & (char_idx > 0), shimmer, char_idx)

        screen.fill(BG)
        ys, xs = np.nonzero((char_idx > 0) & visible)
        c_list = char_idx[ys, xs].tolist()
        r_list = quant_col[ys, xs, 0].tolist()
        g_list = quant_col[ys, xs, 1].tolist()
        b_list = quant_col[ys, xs, 2].tolist()
        x_px = (xs * cw).tolist()
        y_px = (ys * ch).tolist()

        for k, rv, gv, bv, px, py in zip(c_list, r_list, g_list, b_list, x_px, y_px):
            screen.blit(get_glyph(k, (rv, gv, bv)), (px, py))

        if scanlines is not None:
            screen.blit(scanlines, (0, 0))

        if show_hud:
            hud = hud_font.render(
                f"{mode_name} | {speed:.1f}x | C:color F:full R:restart H:hide",
                True, (170, 170, 170)
            )
            screen.blit(hud, (10, win_h - 20))

        pygame.display.flip()
        clock.tick(RENDER_FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
