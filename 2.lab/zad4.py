"""LV2 - Zadatak 4: adaptivni Comic filter."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def quantize(image):
    return image // 32 * 32 + 16

def clean_edges(edges, min_area):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255

def texture_map(gray, scale):
    g = gray.astype(np.float32)
    sigma = max(2, 5 * scale)
    mean = cv2.GaussianBlur(g, (0, 0), sigma)
    mean_sq = cv2.GaussianBlur(g * g, (0, 0), sigma)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    return np.clip((std - 3) / 17, 0, 1)

def structure(gray, scale):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = [cv2.GaussianBlur(a, (0, 0), max(1.5, 3 * scale)) for a in (gx * gx, gy * gy, gx * gy)]
    angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    nx, ny = (np.cos(angle), np.sin(angle))
    return (nx, ny)

def directional_blur(image, dx, dy, sigma):
    h, w = image.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = np.zeros_like(image, dtype=np.float32)
    total = 0.0
    for s in range(-int(np.ceil(2 * sigma)), int(np.ceil(2 * sigma)) + 1):
        weight = np.exp(-0.5 * (s / sigma) ** 2)
        out += weight * cv2.remap(image, x + s * dx, y + s * dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

        total += weight

    return out / total

def flow_lines(gray, nx, ny, scale):
    g = gray.astype(np.float32)
    narrow = directional_blur(g, nx, ny, max(0.65, 0.9 * scale))
    wide = directional_blur(g, nx, ny, max(1.3, 2 * scale))
    dog = narrow - wide
    response = directional_blur(dog, -ny, nx, max(1.3, 2.5 * scale))
    return np.clip((-response - 3) / 9, 0, 1)

def halftone(color, lum, scale, detail):
    local = cv2.GaussianBlur(lum, (0, 0), max(5, 22 * scale))
    relief = np.clip((local - lum) / 55, 0, 1)
    tone = np.clip((235 - lum) / 235, 0, 1)
    y, x = np.ogrid[:lum.shape[0], :lum.shape[1]]
    period = max(4, round(6 * scale))
    u = (x + y) / (period * np.sqrt(2))
    v = (x - y) / (period * np.sqrt(2))
    dist = np.sqrt((u % 1 - 0.5) ** 2 + (v % 1 - 0.5) ** 2)
    radius = 0.23 + 0.09 * tone + 0.12 * relief
    aa = 0.5 / period
    coverage = np.clip((radius - dist + aa) / (2 * aa), 0, 1)
    strength = (0.18 + 0.43 * relief) * (1 - 0.55 * detail)
    return color * (1 - (coverage * strength)[..., None])

def hatching(color, lum, scale):
    local = cv2.GaussianBlur(lum, (0, 0), max(5, 28 * scale))
    shadow = np.clip((local - lum - 8) / 40, 0, 1)
    y, x = np.ogrid[:lum.shape[0], :lum.shape[1]]
    period = max(5, round(8 * scale))
    coordinate = (x + y) / (period * np.sqrt(2))
    distance = np.abs(coordinate % 1 - 0.5)
    width = 0.05 + 0.08 * shadow
    aa = 0.5 / period
    coverage = np.clip((width - distance + aa) / (2 * aa), 0, 1)
    return color * (1 - (0.85 * coverage * shadow)[..., None])

def comic_filter(image, bonus=True):
    scale = float(np.clip(min(image.shape[:2]) / 1024, 0.35, 2))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), max(0.8, 1.7 * scale))
    edges = cv2.Canny(blurred, 48, 125, L2gradient=True)
    ksize = max(3, 2 * round(4 * scale) + 1)
    smooth = cv2.medianBlur(image, ksize)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    if bonus:
        detail = texture_map(gray, scale)
        nx, ny = structure(gray, scale)
        fine = directional_blur(image.astype(np.float32), -ny, nx, max(0.9, 2.8 * scale))
        flat = cv2.bilateralFilter(smooth, 9, 22, max(3, 8 * scale))
        weight = detail[..., None]
        smooth = np.rint(flat * (1 - weight) + fine * weight).astype(np.uint8)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        for channel in cv2.split(lab)[1:]:
            channel = cv2.GaussianBlur(channel, (5, 5), max(0.7, 1.2 * scale))
            color_edges = cv2.Canny(channel, 20, 55, L2gradient=True)
            edges |= color_edges
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        edges = clean_edges(edges, max(5, round(18 * scale)))
    thick = cv2.dilate(edges, kernel) > 0
    ink = thick

    if bonus:
        thin = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0
        ink = thin | thick & (detail < (0.35 if scale < 0.8 else 0.8))

    if bonus:
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
        value = hsv[..., 2] / 255
        contrast = value + 0.3 * value * (1 - value) * (2 * value - 1)
        lifted = np.power(value, 0.78)
        corrected = contrast * (1 - detail) + lifted * detail
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(hsv[..., 2].astype(np.uint8)).astype(np.float32) / 255
        dark_weight = 0.65 * detail * np.clip((0.55 - value) / 0.35, 0, 1)
        hsv[..., 2] = np.clip(corrected * (1 - dark_weight) + enhanced * dark_weight, 0, 1) * 255
        color = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        color *= np.array([0.96, 1, 1.035], dtype=np.float32)
        lum = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = cv2.GaussianBlur(lum, (0, 0), max(5, 28 * scale))
        shadow = np.clip((base - lum - 5) / 45, 0, 1)
        shadow = shadow * shadow * (3 - 2 * shadow)
        color *= 1 - (0.2 * shadow * (1 - 0.65 * detail))[..., None]
        flow = flow_lines(gray, nx, ny, scale)
        color *= 1 - (0.48 * flow * detail)[..., None]
        color = halftone(color, lum, scale, detail)
        color = hatching(color, lum, scale)
        bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
        y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
        threshold = (bayer[y % 4, x % 4] + 0.5) / 16 - 0.5
        color += (12 * threshold * (1 - detail) ** 2)[..., None]
        smooth = np.clip(color, 0, 255).astype(np.uint8)

    result = quantize(smooth)
    result[ink] = 0
    assert np.all(result[ink] == 0)
    assert np.all(result[~ink] % 32 == 16)
    return result

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', default=str(folder / 'ulazna slika.png'))
    parser.add_argument('--basic', action='store_true')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    image = cv2.imread(args.input)
    if image is None:
        parser.error('Slika nije ucitana: ' + args.input)
    result = comic_filter(image, bonus=not args.basic)
    output = folder / ('basic.png' if args.basic else 'comic.png')
    if not cv2.imwrite(str(output), result):
        raise OSError('Cuvanje slike nije uspelo.')
    print('Sacuvano:', output)

    if args.show:
        comparison = np.hstack((image, result))
        name = 'Original vs Comic filter'
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        h, w = comparison.shape[:2]
        dw = min(1500, w)
        cv2.resizeWindow(name, dw, round(h * dw / w))
        cv2.imshow(name, comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
