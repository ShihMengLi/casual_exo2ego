"""Select and label people in the detection frame."""
import numpy as np


def largest_people(boxes, scores, image_hw, min_area_fraction, score_threshold, limit=3):
    if not 1 <= limit <= 3:
        raise ValueError("Select between one and three people")
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("Detection box/score length mismatch")
    h, w = image_hw
    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
    boxes = np.clip(boxes, [0, 0, 0, 0], [w, h, w, h])
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    valid = np.flatnonzero(finite & (scores >= score_threshold) & (areas > 0)
                           & (areas >= h * w * min_area_fraction))
    order = sorted(valid, key=lambda i: (-areas[i], -scores[i], i))[:limit]
    return [dict(track_id=rank + 1, seed_box_xyxy=boxes[i].tolist(),
                 seed_score=float(scores[i]), seed_box_area=float(areas[i]))
            for rank, i in enumerate(order)]


def draw_person_boxes(frame, selection, selected_id=None):
    """Draw the detection boxes and person IDs on a PIL preview frame."""
    from PIL import ImageDraw, ImageFont

    tracking_h, tracking_w = selection["tracking_image_hw"]
    scale_x, scale_y = frame.width / tracking_w, frame.height / tracking_h
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=max(18, frame.width // 45))
    width = max(3, frame.width // 250)
    for person in selection["people"]:
        x1, y1, x2, y2 = person["seed_box_xyxy"]
        box = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
        selected = person["track_id"] == selected_id
        color = "#27e28d" if selected else "#ffd166"
        draw.rectangle(box, outline=color, width=width * (2 if selected else 1))
        label = f"Person {person['track_id']}" + (" · selected" if selected else "")
        xy = (max(0, box[0]), max(0, box[1] - font.size - 10))
        draw.rectangle(draw.textbbox(xy, label, font=font), fill="#111827")
        draw.text(xy, label, fill=color, font=font)
