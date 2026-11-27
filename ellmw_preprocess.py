from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

from common import BBox


def binarize(image: Image.Image, config: dict) -> np.ndarray:
    gray = np.asarray(image.convert("L"))
    denoised = cv2.medianBlur(gray, 3)
    block = min(config["adaptive_block_size"], min(gray.shape) // 2 * 2 - 1)
    if block < 3:
        raise ValueError("Image is too small for adaptive thresholding.")
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, config["adaptive_c"],
    )
    if config["remove_ruling_lines"]:
        for orientation, size, fraction in [
            ("horizontal", image.width, config["ruling_width_fraction"]),
            ("vertical", image.height, config["ruling_height_fraction"]),
        ]:
            minimum = max(config["ruling_min_length"], round(size * fraction))
            lines = cv2.HoughLinesP(
                255 - binary, 1, np.pi / 1800, threshold=minimum,
                minLineLength=minimum, maxLineGap=config["ruling_max_gap"],
            )
            if lines is None:
                continue
            for x0, y0, x1, y1 in lines.reshape(-1, 4):
                angle = abs(np.degrees(np.arctan2(float(y1 - y0), float(x1 - x0))))
                deviation = min(angle, 180 - angle) if orientation == "horizontal" else abs(90 - angle)
                if deviation <= config["ruling_max_angle_degrees"]:
                    cv2.line(binary, (int(x0), int(y0)), (int(x1), int(y1)), 255,
                             config["ruling_mask_thickness"])
    return binary


def runs(mask: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(indices) > gap + 1) + 1
    return [(int(group[0]), int(group[-1]) + 1) for group in np.split(indices, cuts)]


def ink_mask(image: Image.Image, config: dict) -> np.ndarray:
    """Binary ink mask with ruled/margin lines removed by morphological opening."""
    gray = np.asarray(image.convert("L"))
    block = min(config["adaptive_block_size"], min(gray.shape) // 2 * 2 - 1)
    if block < 3:
        raise ValueError("Image is too small for adaptive thresholding.")
    ink = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 3), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, config["adaptive_c"],
    )
    if config["remove_ruling_lines"]:
        height, width = ink.shape
        segment = config["ruling_segment_length"]
        rules = np.zeros_like(ink)
        # Horizontal: chain short straight runs so slightly curved/slanted rules survive.
        runs_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, segment), np.uint8))
        joined = cv2.dilate(runs_h, np.ones((5, 15), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
        minimum = max(config["ruling_min_length"], round(width * config["ruling_width_fraction"]))
        half = config["ruling_mask_thickness"] // 2
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_WIDTH] >= minimum:
                ys, xs = np.nonzero((labels == index) & (runs_h > 0))
                if xs.size < 2:
                    continue
                # Fit the (possibly curved) rule and erase a thin band along its whole span,
                # which also removes faint gaps the opening missed.
                coefficients = np.polyfit(xs, ys, 2 if np.ptp(xs) > 300 else 1)
                columns = np.arange(max(0, xs.min() - 20), min(width, xs.max() + 21))
                centres = np.round(np.polyval(coefficients, columns)).astype(int)
                for column, centre in zip(columns, centres):
                    rules[max(0, centre - half):max(0, centre + half + 1), column] = 255
        # Vertical: only long thin bars near the left/right edges (margin rules).
        runs_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((segment, 1), np.uint8))
        joined = cv2.dilate(runs_v, np.ones((15, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
        minimum = max(config["vertical_ruling_min_length"],
                      round(height * config["ruling_height_fraction"]))
        for index in range(1, count):
            left, w, h = (stats[index, cv2.CC_STAT_LEFT], stats[index, cv2.CC_STAT_WIDTH],
                          stats[index, cv2.CC_STAT_HEIGHT])
            near_edge = left < 0.15 * width or left + w > 0.85 * width
            if (h >= minimum or (near_edge and h >= 0.9 * height)) and w <= 0.2 * h:
                rules[(labels == index) & (runs_v > 0)] = 255
        ink = cv2.subtract(ink, cv2.dilate(rules, np.ones((3, 3), np.uint8)))
    return ink > 0


def _line_peaks(profile: np.ndarray, spacing: float) -> list[int]:
    window = max(3, int(spacing / 2) | 1)
    smooth = np.convolve(profile, np.ones(window) / window, mode="same")
    floor = 0.15 * smooth.max()
    candidates = [y for y in range(1, len(smooth) - 1)
                  if smooth[y] >= floor and smooth[y] >= smooth[y - 1] and smooth[y] >= smooth[y + 1]]
    peaks: list[int] = []
    for y in sorted(candidates, key=lambda value: -smooth[value]):
        if all(abs(y - peak) >= 0.75 * spacing for peak in peaks):
            peaks.append(y)
    return sorted(peaks)


def _components(ink: np.ndarray, config: dict):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    components = [index for index in range(1, count)
                  if stats[index, cv2.CC_STAT_AREA] >= config["min_ink_pixels"]]
    if not components:
        return labels, stats, centroids, [], [], 0.0
    heights = np.array([stats[index, cv2.CC_STAT_HEIGHT] for index in components])
    areas = np.array([stats[index, cv2.CC_STAT_AREA] for index in components])
    text_height = float(np.median(heights[areas >= np.percentile(areas, 50)]))
    major, minor = [], []
    for index in components:
        width, height = stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]
        if height >= config["major_height_fraction"] * text_height or width >= 0.6 * text_height:
            if width < 0.12 * height and height > 2 * text_height:
                continue  # residual margin/vertical rule fragment
            major.append(index)
        else:
            minor.append(index)
    return labels, stats, centroids, major, minor, text_height


def segment_word_images(image: Image.Image, config: dict) -> list[tuple[int, BBox, Image.Image]]:
    """Connected-component word segmentation.

    Components are assigned to text lines by their ink centre of mass (robust to
    descenders crossing ruled lines) and grouped into words by horizontal gaps.
    Components spanning several lines are cut midway between line centres.
    Each crop contains only its own word's ink on a white background.
    """
    ink = ink_mask(image, config)
    labels, stats, centroids, major, minor, text_height = _components(ink, config)
    if not major:
        return []
    profile = np.zeros(ink.shape[0])
    for index in major:
        profile += (labels == index).sum(axis=1)
    peaks = _line_peaks(profile, text_height)
    if len(peaks) > 1:
        pitch = float(np.median(np.diff(peaks)))
        cuts = [(upper + lower) // 2 for upper, lower in zip(peaks, peaks[1:])]
        split = False
        for index in major:
            top, height = stats[index, cv2.CC_STAT_TOP], stats[index, cv2.CC_STAT_HEIGHT]
            if height > 1.4 * pitch:
                for cut in cuts:
                    if top + 0.2 * pitch < cut < top + height - 0.2 * pitch:
                        band = labels[cut - 1:cut + 2]
                        band[band == index] = 0
                        split = True
        if split:
            labels, stats, centroids, major, minor, text_height = _components(labels > 0, config)
    line_of = {index: int(np.argmin([abs(centroids[index][1] - peak) for peak in peaks]))
               for index in major}
    words: list[tuple[int, list[int]]] = []
    for line in range(len(peaks)):
        members = sorted((index for index in major if line_of[index] == line),
                         key=lambda index: stats[index, cv2.CC_STAT_LEFT])
        if not members:
            continue
        line_height = float(np.median([stats[index, cv2.CC_STAT_HEIGHT] for index in members]))
        gap = config["word_gap_height_ratio"] * min(line_height, text_height * 1.5)
        current, right = [members[0]], stats[members[0], cv2.CC_STAT_LEFT] + stats[members[0], cv2.CC_STAT_WIDTH]
        for index in members[1:]:
            left = stats[index, cv2.CC_STAT_LEFT]
            if left - right > gap:
                words.append((line, current))
                current = []
            current.append(index)
            right = max(right, left + stats[index, cv2.CC_STAT_WIDTH])
        words.append((line, current))

    def bounds(members: list[int]) -> tuple[int, int, int, int]:
        return (min(stats[i, cv2.CC_STAT_LEFT] for i in members),
                min(stats[i, cv2.CC_STAT_TOP] for i in members),
                max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in members),
                max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in members))

    margin = 0.3 * text_height
    word_bounds = [bounds(members) for _, members in words]
    for index in minor:
        cx, cy = centroids[index]
        for (left, top, right, bottom), (_, members) in zip(word_bounds, words):
            if left - margin <= cx <= right + margin and top - margin <= cy <= bottom + margin:
                members.append(index)
                break
    padding = config["crop_padding"]
    output = []
    for line, members in words:
        left, top, right, bottom = bounds(members)
        if max(right - left, bottom - top) < config["min_word_size"]:
            continue  # isolated dots, dotted form leaders, specks
        box = (max(0, left - padding), max(0, top - padding),
               min(image.width, right + padding), min(image.height, bottom + padding))
        patch = np.isin(labels[box[1]:box[3], box[0]:box[2]], members)
        crop = Image.fromarray(np.where(patch, 0, 255).astype(np.uint8))
        output.append((line, tuple(int(value) for value in box), crop))
    return output


def segment_words(image: Image.Image, config: dict) -> list[tuple[int, BBox]]:
    return [(line, box) for line, box, _ in segment_word_images(image, config)]


def prepare_word(image: Image.Image, config: dict) -> np.ndarray:
    binary = binarize(image, config)
    ink = (binary == 0).astype(np.uint8)
    best_angle, best_score = 0, float("-inf")
    center = (image.width / 2, image.height / 2)
    for angle in range(-config["max_skew_degrees"], config["max_skew_degrees"] + 1):
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        candidate = cv2.warpAffine(ink, matrix, image.size)
        score = float(np.square(candidate.sum(axis=1, dtype=np.float64)).sum())
        if score > best_score:
            best_angle, best_score = angle, score
    matrix = cv2.getRotationMatrix2D(center, best_angle, 1)
    corrected = cv2.warpAffine(
        binary, matrix, image.size, flags=cv2.INTER_NEAREST, borderValue=255
    )
    resized = ImageOps.pad(
        Image.fromarray(corrected), (128, 32),
        method=Image.Resampling.BILINEAR, color=255,
    )
    return (np.asarray(resized, dtype=np.float32) / 127.5 - 1)[None, :, :]
