import cv2
import numpy as np
import pyautogui
import time
import HandTrackingModel as htm

##############################
wCam, hCam = 640, 480
frameR = 100  # Frame reduction for smoother tracking
smoothing = 7
##############################

plocX, plocY = 0, 0
cLocX, cLocY = 0, 0

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(maxHands=1)

wScreen, hScreen = pyautogui.screen.size()

while True:
    # 1. Capture and process frames
    success, img = cap.read()
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)
    
    # 2. Get index and middle finger tip positions
    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]  # Index finger tip
        x2, y2 = lmList[12][1:]  # Middle finger tip
        
        # 3. Check which fingers are up
        fingers = detector.fingersUp()
        # print(fingers)
        
        # 4. Only index finger is moving: move mouse
        if fingers[1] == 1 and fingers[2] == 0:
            # 5. Convert coordinates
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScreen))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScreen))
            
            # 6. Smoothen values
            cLocX = plocX + (x3 - plocX) / smoothing
            cLocY = plocY + (y3 - plocY) / smoothing
            
            # 7. Move mouse
            pyautogui.mouse.move(wScreen - int(cLocX), int(cLocY))
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            
            plocX, plocY = cLocX, cLocY
        
        # 8. Both index and middle fingers are up: clicking mode
        if fingers[1] == 1 and fingers[2] == 1:
            # 9. Find distance between fingers
            length, img, lineInfo = detector.findDistance(8, 12, img)
            # print(length)
            
            # 10. Click mouse if distance is short
            if length < 40:
                cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                pyautogui.mouse.click()
    
    # 11. Frame rate
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
    
    # 12. Display
    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
