## Track Index Finger Tip Movement

import cv2
import numpy as np
import mediapipe as mp
import time


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
cam = cv2.VideoCapture(0)
if not cam.isOpened():
   print("error opening camera")
   exit()

waiting_time = 500
threshold = 30
state = 'waiting'
p0 = None
t0 = None
mov = None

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
            for hand_landmarks in results.multi_hand_landmarks:
                # mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                org = hand_landmarks.landmark[8]
                x = int(org.x * w)
                y = int(org.y * h)
                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                if not t0:
                    t0 = int(time.time() * 1000)
                else:
                    t1 = int(time.time() * 1000)
                    if t1 - t0 >= waiting_time:
                        state = 'proceeding'
                if state == 'waiting':
                    p0 = np.array([x, y])
                elif state == 'proceeding':
                    cv2.circle(frame, p0, 10, (255,0, 0), -1)
                    p1 = np.array([x, y])
                    d = p1 - p0
                    mov = None
                    if d[0] > threshold:
                        mov = 'Right'
                    elif d[0] < -threshold:
                        mov = 'Left'
                    elif d[1] > threshold:
                        mov = 'Down'
                    elif d[1] < -threshold:
                        mov = 'Up'
                    if mov:
                        t0 = None
                        state = 'waiting'
                        print(mov)
                if mov:
                    cv2.putText(frame, "Movement: " + mov, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


        cv2.imshow("frame", frame)
        if cv2.waitKey(1) == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()


