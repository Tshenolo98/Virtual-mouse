import cv2
import numpy as np
import pyautogui
import time
import HandTrackingModel as htm  # Make sure this custom module is available

##############################
wCam, hCam = 640, 480
frameR = 100  # Frame Reduction
smoothing = 7
clickCooldown = 0
rightClickCooldown = 0
dragging = False
##############################

plocX, plocY = 0, 0
cLocX, cLocY = 0, 0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera not accessible.")
    exit()

cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(maxHands=1)
wScreen, hScreen = pyautogui.size()
pTime = time.time()

while True:
    success, img = cap.read()
    if not success:
        print("Error: Failed to capture image.")
        break

    img = detector.FindHands(img)
    lmList, bbox = detector.findPosition(img)

    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]   # Index tip
        x2, y2 = lmList[12][1:]  # Middle tip
        fingers = detector.fingerUp()

        # SCROLLING MODE - Only index finger up
        if fingers[1] == 1 and all(f == 0 for f in [fingers[2], fingers[3], fingers[4]]):
            xCoord = np.interp(x1, (frameR, wCam - frameR), (0, wScreen))
            yCoord = np.interp(y1, (frameR, hCam - frameR), (0, hScreen))
            cLocX = plocX + (xCoord - plocX) / smoothing
            cLocY = plocY + (yCoord - plocY) / smoothing
            pyautogui.moveTo(wScreen - int(cLocX), int(cLocY))
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            plocX, plocY = cLocX, cLocY

        # LEFT CLICK - Index and Middle up AND fingers close together
        elif fingers[1] == 1 and fingers[2] == 1 and all(f == 0 for f in [fingers[3], fingers[4]]):
            length, img, lineInfo = detector.findDistance(8, 12, img)
            cv2.line(img, (lineInfo[0], lineInfo[1]), (lineInfo[2], lineInfo[3]), (200, 200, 200), 2)
            cv2.circle(img, (lineInfo[4], lineInfo[5]), 10, (255, 255, 255), cv2.FILLED)

            if length < 30 and time.time() - clickCooldown > 0.5:
                pyautogui.click()
                clickCooldown = time.time()
                cv2.circle(img, (x1, y1), 20, (0, 255, 0), cv2.FILLED)
                cv2.putText(img, "Left Click", (x1 + 20, y1 - 20), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            elif length < 50:
                cv2.putText(img, "Ready", (x1 + 20, y1 - 20), cv2.FONT_HERSHEY_PLAIN, 2, (200, 200, 200), 2)

        # RIGHT CLICK - Index, Middle, Ring up
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 0:
            if time.time() - rightClickCooldown > 0.7:
                pyautogui.click(button='right')
                rightClickCooldown = time.time()
                cv2.circle(img, (x1, y1), 20, (0, 0, 255), cv2.FILLED)
                cv2.putText(img, "Right Click", (x1 + 20, y1 - 20), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)

        # DOUBLE CLICK - All fingers except thumb
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
            if time.time() - clickCooldown > 0.7:
                pyautogui.doubleClick()
                clickCooldown = time.time()
                cv2.circle(img, (x1, y1), 20, (255, 255, 0), cv2.FILLED)
                cv2.putText(img, "Double Click", (x1 + 20, y1 - 20), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        # DRAG MODE - Index and Pinky up
        elif fingers[1] == 1 and fingers[4] == 1:
            if not dragging:
                dragging = True
                print("Start Dragging...")
                plocX, plocY = cLocX, cLocY
            xCoord = np.interp(x1, (frameR, wCam - frameR), (0, wScreen))
            yCoord = np.interp(y1, (frameR, hCam - frameR), (0, hScreen))
            cLocX = plocX + (xCoord - plocX) / smoothing
            cLocY = plocY + (yCoord - plocY) / smoothing
            pyautogui.moveTo(wScreen - int(cLocX), int(cLocY))
            cv2.circle(img, (x1, y1), 20, (0, 255, 255), cv2.FILLED)
            cv2.putText(img, "Dragging", (x1 + 20, y1 - 20), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
        else:
            if dragging:
                dragging = False
                print("Stop Dragging")

    # FPS display
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
