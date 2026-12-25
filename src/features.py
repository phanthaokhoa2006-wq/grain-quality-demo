import math
import cv2
import numpy as np

FEATURE_NAMES = ["area", "perimeter", "circularity", "aspect_ratio", "solidity"]

def _compute_contour_features(contour: np.ndarray) -> dict[str, float]:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    circularity = float((4.0 * math.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0

    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    major = max(w, h)
    minor = min(w, h)
    aspect_ratio = float(major / minor) if minor > 0 else 0.0

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / hull_area) if hull_area > 0 else 0.0

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "solidity": solidity,
    }

def _touches_border(contour: np.ndarray, h_img: int, w_img: int, margin: int = 4) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    return (x <= margin) or (y <= margin) or (x + w >= w_img - margin) or (y + h >= h_img - margin)

def _fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)

def extract_grains_features(image_path: str, min_area_ratio: float = 0.002, max_grains: int = 100):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    h_img, w_img = img.shape[:2]
    img_area = float(h_img * w_img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((7, 7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    thresh = _fill_holes(thresh)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = img_area * min_area_ratio

    valid = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area:
            continue
        feats = _compute_contour_features(c)
        x, y, w, h = cv2.boundingRect(c)
        valid.append({
            "contour": c,
            "bbox": (x, y, w, h),
            "area_ratio": area / img_area,
            "touches_border": _touches_border(c, h_img, w_img),
            "features": feats,
        })

    valid.sort(key=lambda item: item["features"]["area"], reverse=True)
    valid = valid[:max_grains]
    if not valid:
        raise ValueError(f"Không tìm thấy contour hạt hợp lệ trong ảnh: {image_path}")

    return img, valid

def extract_geometric_features(image_path: str) -> tuple[dict[str, float], np.ndarray]:
    img, grains = extract_grains_features(image_path)
    best = grains[0]
    contour = best["contour"]
    hull = cv2.convexHull(contour)

    vis = img.copy()
    cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)
    cv2.drawContours(vis, [hull], -1, (255, 0, 0), 1)
    return best["features"], vis

def features_to_vector(feats: dict[str, float]) -> np.ndarray:
    return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float64)
