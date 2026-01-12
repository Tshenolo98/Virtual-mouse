import cv2
import time
import numpy as np
import math
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import pythoncom
from HandTrackingModel import handDetector  # Assuming handDetector is defined in HandTrackingModel

# Initialize webcam settings
wCam, hCam = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0

# Initialize hand detector
detector = handDetector(detectionCon=0.7)

# Get default audio output device
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, pythoncom.CLSCTX_ALL, None)
volume = interface.QueryInterface(IAudioEndpointVolume)

# Get the volume range
volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]

vol = 0
volBarHeight = 250  # Height of the volume bar
volPercentage = 0

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image")
        break

    # Detect hands and get landmarks
    img = detector.FindHands(img)
    lmList, _ = detector.findPosition(img, draw=False)

    if lmList:
        x1, y1 = lmList[4][1], lmList[4][2]  # Thumb tip coordinates
        x2, y2 = lmList[8][1], lmList[8][2]  # Index finger tip coordinates

        # Calculate center coordinates between thumb and index finger
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Draw circles and lines on fingers and hands
        cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

        # Calculate the length between thumb and index finger
        length = math.hypot(x2 - x1, y2 - y1)

        # Interpolate length to volume range
        vol = np.interp(length, [50, 300], [minVol, maxVol])
        volPercentage = np.interp(length, [50, 300], [0, 100])

        # Ensure vol is within valid range
        vol = np.clip(vol, minVol, maxVol)
        volScalar = np.clip((vol - minVol) / (maxVol - minVol), 0, 1)  # Scalar value must be between 0 and 1

        # Set volume level based on hand gesture
        try:
            volume.SetMasterVolumeLevelScalar(volScalar, None)
        except Exception as e:
            print(f"Error setting volume: {e}")
            print(f"Volume Scalar: {volScalar}, Volume: {vol}")

        # Determine color of volume bar based on the volume percentage
        if volPercentage >= 70:
            color = (0, 0, 255)  # Red color for volume 70% or above
        else:
            color = (0, 255, 0)  # Green color for volume below 70%

        # Calculate height and top position of filled volume bar
        volBarHeight = np.interp(volPercentage, [0, 100], [0, 250])  # Adjusted to start from bottom
        volBarTop = 400 - int(volBarHeight)  # Calculate top position correctly

        # Draw volume bar background
        cv2.rectangle(img, (50, 100), (85, 400), (255, 0, 0), 3)

        # Draw filled volume bar
        cv2.rectangle(img, (50, volBarTop), (85, 400), color, cv2.FILLED)

    else:
        # If no hand is detected, set default color and reset volume
        color = (255, 0, 0)
        vol = 0
        volPercentage = 0

    # Draw percentage text
    cv2.putText(img, f'Vol: {int(volPercentage)}%', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, color, 3)

    # Display FPS on screen
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX, 1, color, 3)

    # Show the output image
    cv2.imshow("Img", img)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()
