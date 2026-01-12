import cv2
import numpy as np
import pyautogui
import time
from HandTrackingModel import handDetector  # Assuming this is correctly defined

# Configuration
wCam, hCam = 640, 480
frameR = 100  # Frame reduction for smoother tracking
smoothing = 7

# Variables
plocX, plocY = 0, 0
cLocX, cLocY = 0, 0

# Function to constrain value within a range
def constrain(value, minimum, maximum):
    return max(minimum, min(value, maximum))

# Initialize camera
cap = cv2.VideoCapture(0)  # Ensure using correct camera index
if not cap.isOpened():
    print("Error: Could not open video capture.")
    exit()

cap.set(3, wCam)
cap.set(4, hCam)

# Initialize hand detector
detector = handDetector(maxHands=1)

# Get screen resolution
wScreen, hScreen = pyautogui.size()

# FPS calculation
pTime = 0

while True:
    # Capture frame
    success, img = cap.read()
    if not success:
        print("Error: Could not read frame.")
        break

    img = detector.FindHands(img)
    lmList, bbox = detector.findPosition(img)

    if len(lmList) != 0:
        # Get positions of index and middle fingers
        x1, y1 = lmList[8][1:]  # Index finger tip
        x2, y2 = lmList[12][1:]  # Middle finger tip
        
        # Check finger states
        fingers = detector.fingerUp()

        # 1. Only index finger is up -> Move mouse
        if fingers[1] == 1 and fingers[2] == 0:
            # Convert to screen coordinates
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScreen))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScreen))

            # Smoothen the movement
            cLocX = plocX + (x3 - plocX) / smoothing
            cLocY = plocY + (y3 - plocY) / smoothing

            # Constrain values within screen bounds
            cLocX = constrain(cLocX, 0, wScreen)
            cLocY = constrain(cLocY, 0, hScreen)

            # Move the mouse
            pyautogui.moveTo(wScreen - int(cLocX), int(cLocY))
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)

            plocX, plocY = cLocX, cLocY

        # 2. Both index and middle fingers up -> Click
        if fingers[1] == 1 and fingers[2] == 1:
            length, img, lineInfo = detector.findDistance(8, 12, img)
            if length < 40:  # If distance between fingers is small, click
                cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                pyautogui.click()

        # 3. Right click gesture (three fingers up)
        if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
            pyautogui.rightClick()

        # 4. Left click gesture (index and ring fingers up)
        if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 1:
            pyautogui.leftClick()

    # Frame rate display
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

    # Display the image
    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()
