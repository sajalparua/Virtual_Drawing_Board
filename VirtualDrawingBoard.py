import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# ── MediaPipe ──
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

TIP_IDS = [4, 8, 12, 16, 20]

# ── Colors ──
COLORS = {
    "Yellow": (0,   255, 255),
    "Green":  (0,   255,   0),
    "Blue":   (255,   0,   0),
    "Red":    (0,     0, 255),
    "White":  (255, 255, 255),
    "Eraser": (0,     0,   0),
}
COLOR_NAMES = list(COLORS.keys())
current_color_idx = 0
brush_size = 5

# ── Canvas ──
canvas   = np.zeros((480, 640, 3), dtype=np.uint8)
prev_x, prev_y = None, None

# ── Smoothing ──
smooth_x = deque(maxlen=5)
smooth_y = deque(maxlen=5)

# ── Finger helper ──
def get_fingers(lm, hand_label):
    fingers = []
    fingers.append(1 if (hand_label == "Right" and lm[4].x > lm[3].x) or
                       (hand_label == "Left"  and lm[4].x < lm[3].x) else 0)
    for tip in TIP_IDS[1:]:
        fingers.append(1 if lm[tip].y < lm[tip-2].y else 0)
    return fingers

# ── Gesture detection ──
def detect_gesture(fingers):
    total = sum(fingers)
    # index only = draw
    if fingers[1] == 1 and total == 1:
        return "DRAW"
    # index + middle = move / lift pen
    elif fingers[1] == 1 and fingers[2] == 1 and total == 2:
        return "MOVE"
    # all open = next color
    elif total == 5:
        return "OPEN"
    # fist = clear canvas
    elif total == 0:
        return "FIST"
    # 3 fingers = eraser
    elif fingers[1]==1 and fingers[2]==1 and fingers[3]==1 and total==3:
        return "ERASE"
    else:
        return "OTHER"

# ── Draw toolbar ──
def draw_toolbar(frame, current_color_idx, brush_size, gesture):
    h, w = frame.shape[:2]

    # Background
    cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 20), -1)

    # Color swatches
    swatch_w = 80
    for i, (name, color) in enumerate(COLORS.items()):
        x1 = i * swatch_w
        x2 = x1 + swatch_w
        bgr = color if name != "Eraser" else (80, 80, 80)
        cv2.rectangle(frame, (x1, 0), (x2, 60), bgr, -1)

        # Highlight selected
        if i == current_color_idx:
            cv2.rectangle(frame, (x1, 0), (x2, 60), (255, 255, 255), 3)
            cv2.putText(frame, name, (x1+4, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)

    # Brush size indicator
    cv2.putText(frame, f'Size: {brush_size}', (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Gesture label
    gesture_colors = {
        "DRAW":  (0, 255, 255),
        "MOVE":  (255, 200, 0),
        "OPEN":  (0, 255, 0),
        "FIST":  (0, 0, 255),
        "ERASE": (200, 0, 255),
    }
    g_color = gesture_colors.get(gesture, (150,150,150))
    cv2.putText(frame, f'Mode: {gesture}', (w-220, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, g_color, 2)

# ── Draw instructions ──
def draw_instructions(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h-110), (w, h), (20,20,20), -1)
    instructions = [
        "☝ 1 finger = Draw",
        "✌ 2 fingers = Lift pen / Move",
        "🤟 3 fingers = Eraser",
        "🖐 Open hand = Next color",
        "✊ Fist = Clear canvas   Q = Quit"
    ]
    for i, text in enumerate(instructions):
        cv2.putText(frame, text, (10, h-95 + i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

# ── Main Loop ──
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Track open hand to avoid rapid color switching
prev_gesture      = "OTHER"
open_held         = False

print("Virtual Drawing Board ready! Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    h, w   = frame.shape[:2]
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = "OTHER"

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks, result.multi_handedness
        ):
            lm         = hand_landmarks.landmark
            hand_label = handedness.classification[0].label
            fingers    = get_fingers(lm, hand_label)
            gesture    = detect_gesture(fingers)

            # Smooth index tip position
            smooth_x.append(int(lm[8].x * w))
            smooth_y.append(int(lm[8].y * h))
            ix = int(sum(smooth_x) / len(smooth_x))
            iy = int(sum(smooth_y) / len(smooth_y))

            # ── DRAW ──
            if gesture == "DRAW" and iy > 70:   # don't draw in toolbar
                color = COLORS[COLOR_NAMES[current_color_idx]]
                if prev_x is not None:
                    cv2.line(canvas, (prev_x, prev_y),
                             (ix, iy), color, brush_size)
                prev_x, prev_y = ix, iy
                cv2.circle(frame, (ix, iy), brush_size//2+3, color, -1)

            # ── ERASE ──
            elif gesture == "ERASE":
                cv2.circle(canvas, (ix, iy), 30, (0,0,0), -1)
                cv2.circle(frame,  (ix, iy), 30, (80,80,80), 2)
                prev_x, prev_y = None, None

            # ── CLEAR ──
            elif gesture == "FIST":
                canvas[:] = 0   # wipe canvas
                prev_x, prev_y = None, None

            # ── NEXT COLOR ──
            elif gesture == "OPEN" and not open_held:
                current_color_idx = (current_color_idx + 1) % len(COLOR_NAMES)
                open_held = True
                prev_x, prev_y = None, None

            # ── LIFT PEN ──
            else:
                prev_x, prev_y = None, None

            # Reset open_held
            if gesture != "OPEN":
                open_held = False

            # Draw cursor
            cur_color = COLORS[COLOR_NAMES[current_color_idx]]
            cv2.circle(frame, (ix, iy), brush_size+4, cur_color, -1)
            cv2.circle(frame, (ix, iy), brush_size+6, (255,255,255), 1)

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    # Blend canvas onto frame
    combined = cv2.addWeighted(frame, 0.6, canvas, 0.8, 0)

    # UI
    draw_toolbar(combined, current_color_idx, brush_size, gesture)
    draw_instructions(combined)

    cv2.imshow("Virtual Drawing Board", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('+') or key == ord('='):
        brush_size = min(brush_size + 2, 30)   # increase brush
    elif key == ord('-'):
        brush_size = max(brush_size - 2, 2)    # decrease brush
    elif key == ord('s'):
        cv2.imwrite("my_drawing.png", canvas)  # save drawing
        print("Drawing saved as my_drawing.png!")

cap.release()
cv2.destroyAllWindows()