# Hand-gesture
This is an AI generated code using prompts for learning purpose

```python
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------
# 1. Download Models Automatically if Not Present
# ---------------------------------------------------------
hand_model_path = "hand_landmarker.task"
if not os.path.exists(hand_model_path):
    print("Downloading hand_landmarker.task model...")
    hand_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(hand_url, hand_model_path)

face_model_path = "face_landmarker.task"
if not os.path.exists(face_model_path):
    print("Downloading face_landmarker.task model...")
    face_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(face_url, face_model_path)

# ---------------------------------------------------------
# 2. Initialize HandLandmarker (2+ Hands) & FaceLandmarker
# ---------------------------------------------------------
hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=hand_model_path),
    num_hands=4,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)

face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=face_model_path),
    output_face_blendshapes=True,
    num_faces=2,
    min_face_detection_confidence=0.7,
    min_face_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
face_detector = vision.FaceLandmarker.create_from_options(face_options)

# ---------------------------------------------------------
# 3. Monochrome White Palette (BGR Format)
# ---------------------------------------------------------
PALETTE = {
    "white": (255, 255, 255),      # Pure White for all lines, dots & text
    "soft_white": (220, 220, 225), # Subtle Off-White for thin hand lines
    "hud_bg": (18, 18, 22),        # Clean Obsidian Charcoal
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                # Palm base
]

# Minimal, spaced-out facial anchor landmarks
FACE_SPARSE_POINTS = [
    10, 152, 234, 454, 109, 338, 172, 397,  # Sparse outer face perimeter
    70, 105, 107, 336, 334, 300,            # Brow ends & arches
    33, 133, 362, 263,                      # Eye corners
    1,                                      # Nose tip
    61, 291, 13, 14                         # Mouth corners & lip centers
]


# ---------------------------------------------------------
# 4. Drawing Helpers
# ---------------------------------------------------------
def draw_minimal_pill(img, text, pos, font_scale=0.52, alpha=0.65):
    """Draws a sleek monochrome badge with crisp white text and border."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    pad_x, pad_y = 10, 6

    x1 = max(5, x)
    y1 = max(5, y - th - pad_y)
    x2 = min(img.shape[1] - 5, x1 + tw + pad_x * 2)
    y2 = min(img.shape[0] - 5, y + baseline + pad_y - 2)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), PALETTE["hud_bg"], -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    cv2.rectangle(img, (x1, y1), (x2, y2), PALETTE["white"], 1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x1 + 2, y2), PALETTE["white"], -1)

    cv2.putText(img, text, (x1 + pad_x + 2, y2 - pad_y),
                font, font_scale, PALETTE["white"], thickness, cv2.LINE_AA)


def draw_hand_overlay(img, lm):
    """Draws thin white lines (thickness=1) and tiny white dots on hand joints."""
    h, w, _ = img.shape

    for start_idx, end_idx in HAND_CONNECTIONS:
        x1, y1 = int(lm[start_idx].x * w), int(lm[start_idx].y * h)
        x2, y2 = int(lm[end_idx].x * w), int(lm[end_idx].y * h)
        cv2.line(img, (x1, y1), (x2, y2), PALETTE["soft_white"], 1, cv2.LINE_AA)

    for idx, point in enumerate(lm):
        cx, cy = int(point.x * w), int(point.y * h)
        radius = 2 if idx in (4, 8, 12, 16, 20) else 1
        cv2.circle(img, (cx, cy), radius, PALETTE["white"], -1, cv2.LINE_AA)


def draw_face_dots_only(img, face_lm):
    """Draws a sparse set of tiny white dots (radius=1) on the face with no lines."""
    h, w, _ = img.shape

    for lm_idx in FACE_SPARSE_POINTS:
        fx, fy = int(face_lm[lm_idx].x * w), int(face_lm[lm_idx].y * h)
        cv2.circle(img, (fx, fy), 1, PALETTE["white"], -1, cv2.LINE_AA)


# ---------------------------------------------------------
# 5. Gesture Classifiers
# ---------------------------------------------------------
def classify_hand_gesture(lm, handedness_label):
    fingers = []
    if handedness_label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    for tip in (8, 12, 16, 20):
        fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)

    count = fingers.count(1)
    if count == 0:
        return "Fist"
    elif count == 5:
        return "Open Palm"
    elif fingers == [0, 1, 0, 0, 0]:
        return "One Finger"
    elif fingers == [0, 1, 1, 0, 0]:
        return "Victory"
    elif fingers == [1, 0, 0, 0, 0]:
        return "Thumbs Up"
    elif fingers == [0, 1, 0, 0, 1]:
        return "Rock On"
    return "Unknown"


def classify_face_gesture(blendshapes):
    scores = {b.category_name: b.score for b in blendshapes}
    gestures = []

    smile_avg = (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2
    brow_up = scores.get("browInnerUp", 0)
    jaw_open = scores.get("jawOpen", 0)
    blink_l = scores.get("eyeBlinkLeft", 0)
    blink_r = scores.get("eyeBlinkRight", 0)

    if smile_avg > 0.5:
        gestures.append("Smiling")
    if jaw_open > 0.5:
        gestures.append("Mouth Open")
    if brow_up > 0.5:
        gestures.append("Eyebrows Raised")
    if blink_l > 0.6 and blink_r < 0.3:
        gestures.append("Left Wink")
    elif blink_r > 0.6 and blink_l < 0.3:
        gestures.append("Right Wink")
    elif blink_l > 0.6 and blink_r > 0.6:
        gestures.append("Eyes Closed")

    return ", ".join(gestures) if gestures else "Neutral"


# ---------------------------------------------------------
# 6. Main Webcam Loop
# ---------------------------------------------------------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

    hand_results = hand_detector.detect(mp_image)
    face_results = face_detector.detect(mp_image)

    hud_y = 36

    # --- Render Hands ---
    if hand_results.hand_landmarks:
        for idx, lm in enumerate(hand_results.hand_landmarks):
            handedness = hand_results.handedness[idx][0].category_name
            gesture = classify_hand_gesture(lm, handedness)

            draw_hand_overlay(img, lm)

            wrist_x, wrist_y = int(lm[0].x * w), int(lm[0].y * h)
            label_text = f"{handedness} Hand: {gesture}"
            draw_minimal_pill(img, label_text, (wrist_x - 45, wrist_y + 32), font_scale=0.48)
            draw_minimal_pill(img, label_text, (16, hud_y), font_scale=0.52)
            hud_y += 34
    else:
        draw_minimal_pill(img, "Hands: Waiting...", (16, hud_y), font_scale=0.52)
        hud_y += 34

    # --- Render Faces ---
    if face_results.face_landmarks and face_results.face_blendshapes:
        for idx, face_lm in enumerate(face_results.face_landmarks):
            face_gesture = classify_face_gesture(face_results.face_blendshapes[idx])
            draw_face_dots_only(img, face_lm)

            top_x, top_y = int(face_lm[10].x * w), int(face_lm[10].y * h)
            face_text = f"Face {idx + 1}: {face_gesture}"
            draw_minimal_pill(img, face_text, (top_x - 65, max(30, top_y - 16)), font_scale=0.48)
            draw_minimal_pill(img, face_text, (16, hud_y), font_scale=0.52)
            hud_y += 34
    else:
        draw_minimal_pill(img, "Face: Waiting...", (16, hud_y), font_scale=0.52)

    cv2.imshow("Multi-Hand & Face Gesture AI", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```
