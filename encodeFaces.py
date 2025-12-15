import cv2
print('ok OpenCV ' + cv2.__version__)
from cv2Jtex import JTex
import face_recognition as fr
print('ok Face Recognition ' + fr.__version__)
import pickle
import os
encodings = []
names = []

# Walktime
imageDir='images\\realtime'
for root1,dirs1,files1 in os.walk(imageDir):
    for dir1 in dirs1:
        fullDir1Path=os.path.join(root1,dir1)
        #print(fullDir1Path)
        for root,dirs,files in os.walk(fullDir1Path):
            for file in files:
                fullFilePath=os.path.join(root,file)
                #print(fullFilePath)
                myPicture=fr.load_image_file(fullFilePath)
                encoding=fr.face_encodings(myPicture)[0]
                encodings.append(encoding)
                names.append(dir1)
print(names)
with open('train.kdm','wb') as f:
    pickle.dump(names,f)
    pickle.dump(encodings,f)
    
