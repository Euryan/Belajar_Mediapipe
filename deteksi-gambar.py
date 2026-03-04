import cv2
import mediapipe as mp

gambar = cv2.imread("gambar.jpg")
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
hasil = hands.process(gambar_rgb)

if hasil.multi_hand_landmarks:
    for titik in hasil.multi_hand_landmarks:
        mp_drawing.draw_landmarks(gambar, titik, mp_hands.HAND_CONNECTIONS)
    
    for tangan_idx, (titik, handedness) in enumerate(zip(hasil.multi_hand_landmarks, hasil.multi_handedness)):
        label = handedness.classification[0].label
        print(f'Tangan {tangan_idx + 1} ({label}):')
        for id, landmark in enumerate(titik.landmark):
            x, y, z = landmark.x, landmark.y, landmark.z
            print(f'  Landmark ID {id}: x={x:.2f}, y={y:.2f}, z={z:.2f}')
        print('')

cv2.imshow("Gambar", gambar)
cv2.waitKey(0)
cv2.destroyAllWindows()