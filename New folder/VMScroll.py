import cv2
import numpy as np
import pyautogui
import time
from HandTrackingModel import handDetector

##############################
wCam, hCam = 640, 480
frameR = 100  # Frame reduction for smoother tracking
smoothing = 7
##############################

plocX, plocY = 0, 0
cLocX, cLocY = 0, 0

# Function to constrain value within a range
def constrain(value, minimum, maximum):
    return max(minimum, min(value, maximum))

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video capture.")
    exit()

cap.set(3, wCam)
cap.set(4, hCam)

detector = handDetector(maxHands=1)

wScreen, hScreen = pyautogui.size()

pTime = 0  # Initialize pTime for FPS calculation

while True:
    # 1. Capture and process frames
    success, img = cap.read()
    if not success:
        print("Error: Could not read frame.")
        break

    img = detector.FindHands(img)
    lmList, bbox = detector.findPosition(img)
    
    # 2. Get index finger tip position
    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]  # Index finger tip
        
        # 3. Check which fingers are up
        fingers = detector.fingerUp()
        
        # 4. Only index finger is moving: move mouse
        if fingers[1] == 1 and fingers[2] == 0:
            # 5. Convert coordinates
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScreen))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScreen))
            
            # 6. Smoothen values
            cLocX = plocX + (x3 - plocX) / smoothing
            cLocY = plocY + (y3 - plocY) / smoothing
            
            # 7. Constrain cursor position within screen boundaries
            cLocX = constrain(cLocX, 0, wScreen)
            cLocY = constrain(cLocY, 0, hScreen)
            
            # 8. Move mouse
            pyautogui.moveTo(wScreen - int(cLocX), int(cLocY))
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            
            plocX, plocY = cLocX, cLocY
        
        # 9. Both index and middle fingers are up: clicking mode
        if fingers[1] == 1 and fingers[2] == 1:
            # 10. Find distance between fingers
            length, img, lineInfo = detector.findDistance(8, 12, img)
            
            # 11. Click mouse if distance is short
            if length < 40:
                cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                pyautogui.click()

        # 12. Check for right-click gesture (three fingers up)
        if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
            # 13. Perform right click
            pyautogui.rightClick()
        
        # 14. Check for left-click gesture (index and ring fingers up)
        if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 1:
            # 15. Perform left click
            pyautogui.leftClick()
        
        # 16. Check for scroll mode (four fingers up)
        if fingers[0] == 0 and fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
            # 17. Scroll up or down
            scroll_speed = 10  # Adjust scroll speed as needed
            pyautogui.scroll(scroll_speed)
        
        # 18. Check for selecting mode (all five fingers up)
        if all(fingers):
            # 19. Highlight the item under the cursor
            highlighted_item = (wScreen - int(cLocX), int(cLocY))  # Cursor position
            cv2.circle(img, highlighted_item, 20, (0, 0, 255), 2)  # Highlight with red circle
            
            # 20. Implement selecting action here
            print("Selecting Mode Active")  # Replace with desired action (e.g., simulate selection)
            # Example action:
            pyautogui.click()  # Simulate a click to select
        
    # 21. Frame rate
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
    
    # 22. Display
    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
