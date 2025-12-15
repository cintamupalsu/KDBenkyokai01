import mediapipe as mp
import cv2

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
drawSpecLine=mpDraw.DrawingSpec(thickness=1,circle_radius=2,color=(0,0,255))

faceMesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5)

font=cv2.FONT_HERSHEY_SIMPLEX
fontSize=.3
fontColor=(0,255,255)
fontThick=1

while True:
    _,frame=cam.read()
    frame=cv2.resize(frame,(width,height))
    frameRGB=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=faceMesh.process(frameRGB)
    #print(results.multi_face_landmarks)
    if results.multi_face_landmarks != None:
        for faceLandmarks in results.multi_face_landmarks:
            mpDraw.draw_landmarks(frame,faceLandmarks,mp.solutions.face_mesh.FACEMESH_CONTOURS,drawSpecLine,drawSpecCircle)
            indx=0
            #for lm in faceLandmarks.landmark:
            #    cv2.putText(frame,str(indx),(int(lm.x*width),int(lm.y*height)),font,fontSize,fontColor,fontThick)
            #    indx+=1

    cv2.imshow('My WebCam',frame)
    #cv2.moveWindow('My WebCam',0,0)
    if cv2.waitKey(1)==ord('q'):
        break
cam.release()