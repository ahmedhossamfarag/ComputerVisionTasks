## Track Number of Opened Fingers

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
cam = cv2.VideoCapture(0)
if not cam.isOpened():
   print("error opening camera")
   exit()

fingers = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
threshold = np.cos(np.pi - np.pi / 6)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7) as hands:

    while True:
        ret, frame = cam.read()
        if not ret:
            print("error reading frame")
            break
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            n_opened_fig = 0
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                org = hand_landmarks.landmark[0]
                x = int(org.x * w)
                y = int(org.y * h)

                for finger in fingers:
                    mid = hand_landmarks.landmark[finger[0]]
                    out = hand_landmarks.landmark[finger[1]]
                    x1 = int(mid.x * w)
                    y1 = int(mid.y * h)
                    x2 = int(out.x * w)
                    y2 = int(out.y * h)
                    v1 = np.array([x2 - x1, y2 - y1])
                    v2 = np.array([x - x1, y - y1])
                    cos_th = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    if cos_th < threshold:
                        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.line(frame, (x1, y1), (x, y), (0, 255, 0), 2)
                        n_opened_fig += 1
            cv2.putText(frame, "Figures opened: " + str(n_opened_fig), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


        cv2.imshow("frame", frame)
        if cv2.waitKey(1) == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()