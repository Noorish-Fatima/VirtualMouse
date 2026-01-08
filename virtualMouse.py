import cv2
import numpy as np
import time 
import HandTrackingModule as htm
import autopy


wCam,hCam=640,480
frameReduction=100
smoothening=7


cap=cv2.VideoCapture(0)
cap.set(3,wCam)
cap.set(4,hCam)
pTime=0
pLocX,pLocY=0,0
cLocX,cLocY=0,0
detector=htm.HandDetector(maxHands=1)
wScreen,hScreen=autopy.screen.size()
#print(wScreen,hScreen) #(1680.0 1050.0)
while True:
    #1.Finding the hand landmarks
    success,img=cap.read()
    imgRGB=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    img=detector.findHands(img)
    lmList=detector.findPosition(img)
    #2.Getting the tip of index and middle finger
    if len(lmList)!=0:
        x1,y1=lmList[8][1:]
        x2,y2=lmList[12][1:]
        #print(x1,y1,x2,y2)
        # 3. checking which fingers are up
        fingers=detector.fingersUp()
        #print(fingers)
        # 4.only index finger - moving mode
        cv2.rectangle(img,(frameReduction,frameReduction),(wCam-frameReduction,hCam-frameReduction),(255,0,255),2)
        if fingers[1]==1 and fingers[2]==0:
            # 5.convert coordinates
            x3=np.interp(x1,(frameReduction,wCam-frameReduction),(0,wScreen))
            y3=np.interp(y1,(frameReduction,hCam-frameReduction),(0,hScreen))

            # 6.smoothening values
            cLocX=pLocX+(x3-pLocX)/smoothening
            cLocY=pLocY+(y3-pLocY)/smoothening

            # 7.moving mouse
            autopy.mouse.move(wScreen-cLocX,cLocY)
            cv2.circle(img,(x1,y1),15,(255,0,255),cv2.FILLED)
            pLocX,pLocY=cLocX,cLocY
        # 8.both index and middle fingers are up- clicking mode
        if fingers[1]==1 and fingers[2]==1:
            # 9. finding distance between fingers
            length,img,lineInfo=detector.findDistance(8,12,img)
            print(length)
            # 10. if distance is short- click mouse
            if length<40:
                cv2.circle(img,(lineInfo[4],lineInfo[5]),15,(0,255,0),cv2.FILLED)
                autopy.mouse.click()

    # 11. Frame Rate
    cTime=time.time()
    fps=1/(cTime-pTime)
    pTime=cTime
    cv2.putText(img,str((int(fps))),(20,50),cv2.FONT_HERSHEY_PLAIN,3,(255,0,0),3)
    # 12. display
    cv2.imshow("image",img)

    if cv2.waitKey(1)&0xFF==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()