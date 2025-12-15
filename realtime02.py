import cv2
from camera01 import Gen_Camera
from cv2Jtex import JTex

# camera setting
cam_settings={}
cam_settings['cam_user_id']="unirlf"
cam_settings['cam_user_pw']="Unirlf12345678"
cam_settings['cam_ip']="172.16.122.25"

#cam = Gen_Camera(USB_cam_setting=0) 　　　# USB Cameraを使用する 
cam=Gen_Camera(IP_cam_setting=cam_settings) # IP Cameraを使用する
cam.FaceOn(encodings_file='train.kdm',threshold=0.5)

while True:
    frame = cam.ReadFrame()
    names,locations=cam.RecoFace()
    #print(names,locations)
    for name,location in zip(names,locations):
        top,right,bottom,left=location
        cv2.rectangle(frame,(left,top),(right,bottom),(255,0,0),2)
        frame=JTex.putText(frame,name,(left,top-20),20,(0,0,255))
    
    cv2.imshow('Camera',frame)
    if cv2.waitKey(1) & 0xff ==ord('q'):
        break

cam.close()
cv2.destroyAllWindows()
