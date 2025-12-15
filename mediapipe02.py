import mediapipe as mp
import cv2
import numpy as np
import time 

width=1280
height=720
cam=cv2.VideoCapture(0,cv2.CAP_DSHOW)
cam.set(cv2.CAP_PROP_FRAME_WIDTH,width)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
cam.set(cv2.CAP_PROP_FPS,30)
cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

mpDraw= mp.solutions.drawing_utils # 描画用のインスタンス
mp_face_mesh = mp.solutions.face_mesh # MLソリューションの顔メッシュインスタンス
#drawingSpec = mpDraw.DrawingSpec(thickness=1, circle_radius=1)
drawSpecCircle=mpDraw.DrawingSpec(thickness=1,circle_radius=0,color=(255,0,0))
drawSpecLine=mpDraw.DrawingSpec(thickness=5,circle_radius=2,color=(0,0,255))

faceMesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5)

mp_hands = mp.solutions.hands
hands=mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

font=cv2.FONT_HERSHEY_SIMPLEX
fontSize=.3
fontColor=(0,255,255)
fontThick=1
Interval=0
while True:
    StartTime=time.time()
    blackframe=np.zeros((height,width,3),dtype=np.uint8)
    _,frame=cam.read()
    frame=cv2.resize(frame,(width,height))
    frameRGB=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=faceMesh.process(frameRGB)
    #print(results.multi_face_landmarks)
    if results.multi_face_landmarks != None:
        for faceLandmarks in results.multi_face_landmarks:
            mpDraw.draw_landmarks(blackframe,faceLandmarks,mp.solutions.face_mesh.FACEMESH_CONTOURS,drawSpecCircle,drawSpecLine)
            #indx=0
            #for lm in faceLandmarks.landmark:
            #    cv2.putText(frame,str(indx),(int(lm.x*width),int(lm.y*height)),font,fontSize,fontColor,fontThick)
            #    indx+=1
            #mpDraw.draw_landmarks(blackframe,faceLandmarks,mp.solutions.face_mesh.FACEMESH_IRISES)
    resultsHands=hands.process(frameRGB)
    if resultsHands.multi_hand_landmarks:
        for handLandmarks in resultsHands.multi_hand_landmarks:
            mpDraw.draw_landmarks(blackframe,handLandmarks,mp_hands.HAND_CONNECTIONS,drawSpecCircle,drawSpecLine)
    EndTime = time.time()
    DetlaTime = EndTime-StartTime
    Interval=.95*Interval+.05*1/DetlaTime
    cv2.putText(blackframe,"FPS: "+str(int(Interval)),(5,10),font,fontSize,fontColor,fontThick)
    cv2.imshow('My WebCam',blackframe)
    #cv2.moveWindow('My WebCam',0,0)
    if cv2.waitKey(1)==ord('q'):
        break
cam.release()