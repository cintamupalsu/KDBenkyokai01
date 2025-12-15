import cv2
import face_recognition as fr
import numpy as np
from cv2Jtex import JTex
from threading import Thread
import pickle
import time

class Gen_Camera:
    def __init__(self, IP_cam_setting={}, USB_cam_setting=None,resolution=(1280,720)):
        self.IP_cam_setting = IP_cam_setting
        self.USB_cam_setting = USB_cam_setting

        # common variables
        self.stop=True
        self.stop_face=True
        self.threshold=.5
        self.init_camera(resolution[0],resolution[1])
        success,self.frame = self.cam.read()
        if success:
            self.stop=False

        # face variables
        self.face_names=[]
        self.face_locations=[]

        self.camera_thread=Thread(target=self.CamThread,args=())
        self.camera_thread.daemon=True
        self.camera_thread.start()

    def init_camera(self,width,height):
        if self.IP_cam_setting != {}:
            src = f"rtsp://{self.IP_cam_setting['cam_user_id']}:{self.IP_cam_setting['cam_user_pw']}@{self.IP_cam_setting['cam_ip']}/MediaInput/stream_1"  
            #print(src)
            self.cam=cv2.VideoCapture(src)
        elif self.USB_cam_setting != None:
            self.cam=cv2.VideoCapture(self.USB_cam_setting)
        self.cam.set(cv2.CAP_PROP_FPS, 30)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH,width)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT,height)

    
    def CamThread(self):
        while True:
            if self.stop:
                break
            success, self.frame = self.cam.read()
        print("カメラを停止しました。")

    def ReadFrame(self):
        return self.frame

    def close(self):
        self.stop=True
        self.stop_face=True
        self.camera_thread.join()
        self.cam.release()
    
    def FaceOn(self, encodings_file='train.pkl',threshold=.5):
        with open(encodings_file,'rb') as f:
            names = pickle.load(f)
            knowEncodings = pickle.load(f)
        self.threshold=threshold
        self.stop_face=False
        self.tFace=Thread(target=self.ThreadFace,args=(names,knowEncodings))
        self.tFace.daemon=True
        self.tFace.start()

    def FaceOff(self):
        self.stop_face=True

    def ThreadFace(self,names,encodings):
        while True:
            if self.stop_face:
                break
            unknownFace=cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB)
            self.face_locations=fr.face_locations(unknownFace)
            unknownEncodings=fr.face_encodings(unknownFace,self.face_locations)
            self.face_names.clear()
            for unknownEncoding in unknownEncodings:
                name='分からない'
                matches = fr.compare_faces(encodings,unknownEncoding)
                if True in matches:
                    distances=fr.face_distance(encodings,unknownEncoding)
                    counter=0
                    minDist=1
                    for match,distance in zip(matches,distances):
                        if match and distance<minDist:
                            minDist=distance
                            if minDist<self.threshold:
                                name=names[counter]
                        counter+=1   
                          
                self.face_names.append(name)
        print("顔認証を停止しました。")

    def RecoFace(self):
        return self.face_names, self.face_locations                
