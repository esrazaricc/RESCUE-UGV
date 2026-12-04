import cv2

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1)*max(0, y2-y1)

    aa = (a[2]-a[0])*(a[3]-a[1])
    ab = (b[2]-b[0])*(b[3]-b[1])

    return inter/max(aa+ab-inter, 1e-9)

def restore_bbox(box, angle, w, h):
    x1,y1,x2,y2 = map(float, box)

    if angle == 90:
        box = [y1, h-x2, y2, h-x1]

    elif angle == 270:
        box = [w-y2, x1, w-y1, x2]

    else:
        box = [x1,y1,x2,y2]

    return [
        round(max(0, min(w, box[0])), 2),
        round(max(0, min(h, box[1])), 2),
        round(max(0, min(w, box[2])), 2),
        round(max(0, min(h, box[3])), 2)
    ]

def rotation_predict(model, frame, conf=0.20, imgsz=640):
    h,w = frame.shape[:2]

    views = [
        (0, frame),
        (90, cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)),
        (270, cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE))
    ]

    detections = []

    for angle, image in views:

        result = model.predict(
            source=image,
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            device=__import__('os').getenv('RESCUE_YOLO_DEVICE','cpu'),
            verbose=False
        )[0]

        for item in result.boxes:

            score = float(item.conf[0])

            box = restore_bbox(
                item.xyxy[0].tolist(),
                angle,w,h
            )

            if box[2] <= box[0] or box[3] <= box[1]:
                continue

            detections.append((score, box, angle))

    detections.sort(key=lambda d: d[0], reverse=True)

    merged = []

    for score, box, angle in detections:

        if any(iou(box, old[1]) >= 0.45 for old in merged):
            continue

        merged.append((score, box, angle))

    return merged
