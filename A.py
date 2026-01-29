## Detect Hand & Face

import matplotlib.pyplot as plt
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7) as hands:

    frame = cv2.imread("hands.jpg")
    h, w, _ = frame.shape
    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            thumb_tip = hand_landmarks.landmark[4]

            # Convert normalized coordinates to pixel coords
            x = int(thumb_tip.x * w)
            y = int(thumb_tip.y * h)

            # Draw a circle at the thumb tip
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

    plt.imshow(frame)
    plt.show()


face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
with face.FaceDetection(min_detection_confidence=0.7) as fd:
    img = cv2.imread("hands.jpg")
    results = fd.process(img)
    if results.detections:
        for detection in results.detections:
            mp_drawing.draw_detection(img, detection)
    plt.imshow(img)
    plt.show()
