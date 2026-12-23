import os
import sys
import numpy as np
import pygame

from src.network import NeuralNetwork
from src.train import train_model

# Window & Grid configuration
GRID_SIZE = 28
CELL_SIZE = 20
CANVAS_SIZE = GRID_SIZE * CELL_SIZE  # 560x560 px
PANEL_WIDTH = 420
WINDOW_WIDTH = CANVAS_SIZE + PANEL_WIDTH
WINDOW_HEIGHT = CANVAS_SIZE
FPS = 60

# Color Palette (Modern Dark UI)
BG_DARK = (18, 18, 24)
PANEL_BG = (28, 29, 38)
GRID_LINE = (35, 36, 46)
TEXT_WHITE = (240, 240, 245)
TEXT_MUTED = (150, 155, 170)
ACCENT_GREEN = (46, 204, 113)
ACCENT_BLUE = (52, 152, 219)
BAR_BG = (45, 47, 60)
BORDER_COLOR = (65, 68, 85)


def resize_bilinear_numpy(img, out_h, out_w):
    """Pure NumPy bilinear image resizing from (H, W) to (out_h, out_w)."""
    in_h, in_w = img.shape
    if in_h == 0 or in_w == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    row_ratio = (in_h - 1) / max(1, out_h - 1) if out_h > 1 else 0.0
    col_ratio = (in_w - 1) / max(1, out_w - 1) if out_w > 1 else 0.0

    y = np.arange(out_h, dtype=np.float32) * row_ratio
    x = np.arange(out_w, dtype=np.float32) * col_ratio

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]

    top = (1.0 - wx) * img[y0[:, None], x0[None, :]] + wx * img[y0[:, None], x1[None, :]]
    bottom = (1.0 - wx) * img[y1[:, None], x0[None, :]] + wx * img[y1[:, None], x1[None, :]]
    return ((1.0 - wy) * top + wy * bottom).astype(np.float32)


def preprocess_for_mnist(canvas_grid):
    """
    Normalize a raw 28x28 user drawing to match Yann LeCun's MNIST preprocessing:
    1. Crop bounding box around non-zero pixels.
    2. Aspect-ratio preserving resize to fit inside a 20x20 box.
    3. Translate so the center of mass sits at pixel (14, 14) of a 28x28 grid.
    """
    coords = np.argwhere(canvas_grid > 0.05)
    if coords.size == 0:
        return np.zeros((1, 784), dtype=np.float32), np.zeros((28, 28), dtype=np.float32)

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = canvas_grid[y_min : y_max + 1, x_min : x_max + 1]

    # Fit largest dimension to 20 pixels while preserving aspect ratio
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = resize_bilinear_numpy(cropped, new_h, new_w)

    # Place centered on a temporary 28x28 canvas
    centered = np.zeros((28, 28), dtype=np.float32)
    start_y = (28 - new_h) // 2
    start_x = (28 - new_w) // 2
    centered[start_y : start_y + new_h, start_x : start_x + new_w] = resized

    # Compute center of mass and shift towards (13.5, 13.5)
    total_mass = np.sum(centered)
    if total_mass > 0:
        y_indices, x_indices = np.indices((28, 28), dtype=np.float32)
        cy = np.sum(y_indices * centered) / total_mass
        cx = np.sum(x_indices * centered) / total_mass

        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))

        shifted = np.zeros_like(centered)
        src_y0 = max(0, -shift_y)
        src_y1 = min(28, 28 - shift_y)
        src_x0 = max(0, -shift_x)
        src_x1 = min(28, 28 - shift_x)

        dst_y0 = max(0, shift_y)
        dst_y1 = min(28, 28 + shift_y)
        dst_x0 = max(0, shift_x)
        dst_x1 = min(28, 28 + shift_x)

        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = centered[src_y0:src_y1, src_x0:src_x1]
        centered = shifted

    return centered.reshape(1, 784), centered


def apply_brush(grid, row, col, erase=False):
    """Apply a smooth anti-aliased brush (or eraser) on the 28x28 grid."""
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            r, c = row + dr, col + dc
            if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                dist_sq = dr * dr + dc * dc
                if erase:
                    if dist_sq <= 2:
                        grid[r, c] = 0.0
                else:
                    # Smooth Gaussian-like falloff
                    if dist_sq == 0:
                        intensity = 1.0
                    elif dist_sq == 1:
                        intensity = 0.65
                    elif dist_sq == 2:
                        intensity = 0.30
                    else:
                        intensity = 0.0
                    grid[r, c] = min(1.0, max(grid[r, c], intensity))


def main():
    model_path = "saved_models/mnist_mlp.npz"
    if not os.path.exists(model_path):
        print("Trained model not found. Running training first...")
        train_model(save_path=model_path)

    net = NeuralNetwork()
    net.load(model_path)

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Draw & Guess - MNIST Neural Network From Scratch")
    clock = pygame.time.Clock()

    # Fonts
    font_title = pygame.font.SysFont("Segoe UI", 22, bold=True)
    font_huge = pygame.font.SysFont("Segoe UI", 74, bold=True)
    font_med = pygame.font.SysFont("Segoe UI", 16, bold=True)
    font_small = pygame.font.SysFont("Segoe UI", 14)

    # Drawing state
    canvas_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    probs = np.zeros(10, dtype=np.float32)
    processed_preview = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    is_empty = True

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_c, pygame.K_SPACE, pygame.K_BACKSPACE):
                    canvas_grid.fill(0.0)
                    probs.fill(0.0)
                    processed_preview.fill(0.0)
                    is_empty = True
                elif event.key == pygame.K_ESCAPE:
                    running = False

        # Handle mouse drawing (Left click = Draw, Right click = Erase)
        mouse_buttons = pygame.mouse.get_pressed()
        if mouse_buttons[0] or mouse_buttons[2]:
            mx, my = pygame.mouse.get_pos()
            if 0 <= mx < CANVAS_SIZE and 0 <= my < CANVAS_SIZE:
                col = mx // CELL_SIZE
                row = my // CELL_SIZE
                apply_brush(canvas_grid, row, col, erase=mouse_buttons[2])

                # Real-time inference on updated canvas
                is_empty = bool(np.max(canvas_grid) < 0.05)
                if not is_empty:
                    input_vector, processed_preview = preprocess_for_mnist(canvas_grid)
                    probs = net.forward(input_vector)[0]
                else:
                    probs.fill(0.0)
                    processed_preview.fill(0.0)

        # 1. Render Left Drawing Canvas
        screen.fill(BG_DARK)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                val = int(canvas_grid[r, c] * 255)
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if val > 0:
                    pygame.draw.rect(screen, (val, val, val), rect)
                pygame.draw.rect(screen, GRID_LINE, rect, 1)

        # 2. Render Right Analytics Panel
        panel_rect = pygame.Rect(CANVAS_SIZE, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(screen, PANEL_BG, panel_rect)
        pygame.draw.line(screen, BORDER_COLOR, (CANVAS_SIZE, 0), (CANVAS_SIZE, WINDOW_HEIGHT), 2)

        x_pad = CANVAS_SIZE + 28
        screen.blit(font_title.render("Real-Time MLP Prediction", True, TEXT_WHITE), (x_pad, 20))

        # Top prediction card
        card_rect = pygame.Rect(x_pad, 58, 240, 110)
        pygame.draw.rect(screen, BG_DARK, card_rect, border_radius=10)
        pygame.draw.rect(screen, BORDER_COLOR, card_rect, 1, border_radius=10)

        if not is_empty:
            pred_digit = int(np.argmax(probs))
            confidence = float(probs[pred_digit] * 100.0)
            digit_surf = font_huge.render(str(pred_digit), True, ACCENT_GREEN)
            screen.blit(digit_surf, (x_pad + 24, 58))
            screen.blit(font_med.render(f"Confidence: {confidence:.1f}%", True, TEXT_WHITE), (x_pad + 95, 85))
            screen.blit(font_small.render(f"Class #{pred_digit} Softmax Peak", True, TEXT_MUTED), (x_pad + 95, 112))
        else:
            screen.blit(font_med.render("Draw a digit (0-9)", True, TEXT_MUTED), (x_pad + 42, 100))

        # Normalized 28x28 network input preview box
        preview_x = x_pad + 260
        preview_y = 66
        preview_scale = 3
        preview_box = pygame.Rect(preview_x - 2, preview_y - 2, 28 * preview_scale + 4, 28 * preview_scale + 4)
        pygame.draw.rect(screen, BG_DARK, preview_box)
        pygame.draw.rect(screen, BORDER_COLOR, preview_box, 1)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                v = int(processed_preview[r, c] * 255)
                if v > 0:
                    pygame.draw.rect(
                        screen,
                        (v, v, v),
                        (preview_x + c * preview_scale, preview_y + r * preview_scale, preview_scale, preview_scale),
                    )
        screen.blit(font_small.render("Centered Input", True, TEXT_MUTED), (preview_x - 4, preview_y + 88))

        # 3. Softmax Probability Bars (0 - 9)
        screen.blit(font_med.render("Softmax Output Distribution", True, TEXT_WHITE), (x_pad, 185))
        bars_start_y = 218
        bar_max_w = 270
        pred_digit = int(np.argmax(probs)) if not is_empty else -1

        for digit in range(10):
            y_pos = bars_start_y + digit * 28
            prob = float(probs[digit])
            is_top = digit == pred_digit

            # Digit label
            lbl_color = ACCENT_GREEN if is_top else TEXT_WHITE
            screen.blit(font_med.render(f"{digit}", True, lbl_color), (x_pad + 4, y_pos - 2))

            # Background bar
            bg_bar = pygame.Rect(x_pad + 30, y_pos + 2, bar_max_w, 16)
            pygame.draw.rect(screen, BAR_BG, bg_bar, border_radius=4)

            # Foreground probability bar
            fill_w = int(prob * bar_max_w)
            if fill_w > 0:
                fg_color = ACCENT_GREEN if is_top else ACCENT_BLUE
                fg_bar = pygame.Rect(x_pad + 30, y_pos + 2, fill_w, 16)
                pygame.draw.rect(screen, fg_color, fg_bar, border_radius=4)

            # Percentage text
            pct_text = f"{prob * 100:5.1f}%"
            screen.blit(font_small.render(pct_text, True, lbl_color), (x_pad + 310, y_pos))

        # 4. Controls Footer
        footer_y = WINDOW_HEIGHT - 52
        pygame.draw.line(screen, BORDER_COLOR, (x_pad, footer_y - 8), (WINDOW_WIDTH - 28, footer_y - 8), 1)
        screen.blit(
            font_small.render("Left Click: Draw  |  Right Click: Erase", True, TEXT_MUTED),
            (x_pad, footer_y),
        )
        screen.blit(
            font_small.render("Press [C] or [SPACE] to Clear  |  [ESC] Quit", True, TEXT_MUTED),
            (x_pad, footer_y + 20),
        )

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()