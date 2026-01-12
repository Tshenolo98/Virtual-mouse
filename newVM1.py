import cv2
import numpy as np
import pyautogui
import time
import mediapipe as mp

# Configuration
wCam, hCam = 640, 480  # Camera resolution
frameR = 50  # Reduced frame reduction for larger bounding box
smoothing = 7  # Smoothing factor for cursor movement

# Variables
plocX, plocY = 0, 0  # Previous cursor location
cLocX, cLocY = 0, 0  # Current cursor location
pan_offset_x = 0  # Horizontal panning offset
pan_offset_y = 0  # Vertical panning offset

# Initialize camera
cap = cv2.VideoCapture(0)  # Ensure using correct camera index
if not cap.isOpened():
    print("Error: Could not open video capture.")
    exit()

cap.set(3, wCam)
cap.set(4, hCam)

# Initialize MediaPipe Hand model
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)

# Initialize PyAutoGUI for mouse control
wScreen, hScreen = pyautogui.size()  # Get screen resolution

# FPS calculation
pTime = 0

# Define a larger bounding box for the screen (smaller area within the camera frame)
bbox_screen = [frameR, frameR, wCam - frameR, hCam - frameR]  # [x1, y1, x2, y2]

# Function to constrain value within a range
def constrain(value, minimum, maximum):
    return max(minimum, min(value, maximum))

while True:
    # Capture frame
    success, img = cap.read()
    if not success:
        print("Error: Could not read frame.")
        break

    # Convert frame to RGB for MediaPipe
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(imgRGB)

    if result.multi_hand_landmarks:
        # For each detected hand
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw hand landmarks and connections
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get positions of index and middle fingers
            x1, y1 = int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * wCam), \
                     int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * hCam)
            x2, y2 = int(hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x * wCam), \
                     int(hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y * hCam)

            # Check finger states
            fingers = [
                hand_landmarks.landmark[mp_hands.HandLandmark(4)].y < hand_landmarks.landmark[mp_hands.HandLandmark(3)].y,  # Thumb
                hand_landmarks.landmark[mp_hands.HandLandmark(8)].y < hand_landmarks.landmark[mp_hands.HandLandmark(6)].y,  # Index
                hand_landmarks.landmark[mp_hands.HandLandmark(12)].y < hand_landmarks.landmark[mp_hands.HandLandmark(10)].y,  # Middle
                hand_landmarks.landmark[mp_hands.HandLandmark(16)].y < hand_landmarks.landmark[mp_hands.HandLandmark(14)].y,  # Ring
                hand_landmarks.landmark[mp_hands.HandLandmark(20)].y < hand_landmarks.landmark[mp_hands.HandLandmark(18)].y  # Pinky
            ]

            # 1. Only index finger is up -> Move mouse
            if fingers[1] == 1 and fingers[2] == 0:
                # Convert to screen coordinates within the bounding box
                x3 = np.interp(x1, (bbox_screen[0], bbox_screen[2]), (0, wScreen))
                y3 = np.interp(y1, (bbox_screen[1], bbox_screen[3]), (0, hScreen))

                # Smoothen the movement
                cLocX = plocX + (x3 - plocX) / smoothing
                cLocY = plocY + (y3 - plocY) / smoothing

                # Constrain values within screen bounds
                cLocX = constrain(cLocX, 0, wScreen)
                cLocY = constrain(cLocY, 0, hScreen)

                # Move the mouse
                pyautogui.moveTo(wScreen - int(cLocX), int(cLocY))
                cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)

                # Update panning offset based on cursor movement
                pan_offset_x = int((cLocX - plocX) * 0.5)  # Adjust the multiplier for panning speed
                pan_offset_y = int((cLocY - plocY) * 0.5)  # Adjust the multiplier for panning speed

                plocX, plocY = cLocX, cLocY

            # 2. Both index and middle fingers up -> Click
            if fingers[1] == 1 and fingers[2] == 1:
                length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                if length < 40:  # If distance between fingers is small, click
                    cv2.circle(img, (x2, y2), 15, (0, 255, 0), cv2.FILLED)
                    pyautogui.click()

            # 3. Right click gesture (three fingers up)
            if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
                pyautogui.rightClick()

            # 4. Left click gesture (index and ring fingers up)
            if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 1:
                pyautogui.leftClick()

            # Draw bounding box for the controlling hand
            x_min = min([lm.x for lm in hand_landmarks.landmark]) * wCam
            y_min = min([lm.y for lm in hand_landmarks.landmark]) * hCam
            x_max = max([lm.x for lm in hand_landmarks.landmark]) * wCam
            y_max = max([lm.y for lm in hand_landmarks.landmark]) * hCam
            cv2.rectangle(img, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)

    # Draw bounding box for the screen
    cv2.rectangle(img, (bbox_screen[0], bbox_screen[1]), (bbox_screen[2], bbox_screen[3]), (255, 0, 0), 2)

    # Apply panning effect to the display
    pan_offset_x = constrain(pan_offset_x, -wCam // 2, wCam // 2)  # Constrain panning offset
    pan_offset_y = constrain(pan_offset_y, -hCam // 2, hCam // 2)  # Constrain panning offset

    # Create a black canvas to simulate panning
    canvas = np.zeros_like(img)
    canvas[max(0, pan_offset_y):min(hCam, hCam + pan_offset_y),
           max(0, pan_offset_x):min(wCam, wCam + pan_offset_x)] = img[max(0, -pan_offset_y):min(hCam, hCam - pan_offset_y),
                                                                     max(0, -pan_offset_x):min(wCam, wCam - pan_offset_x)]

    # Frame rate display
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    cv2.putText(canvas, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

    # Display the image with panning effect
    cv2.imshow("Hand Tracking", canvas)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()