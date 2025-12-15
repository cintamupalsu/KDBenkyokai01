import cv2                    #カメラと画像処理のライブラリーです。
import face_recognition as fr #顔認識のライブラリーです。
from cv2Jtex import JTex      #日本語でテキストを書けるのライブラリーです。
import pickle                 #AIモデルをファイルに保存のためのライブラリーです。
import numpy as np            #数値計算を効率的に行うためのライブラリです。

#カメラを設定します。
cam=cv2.VideoCapture(0, cv2.CAP_DSHOW)

#保存したAIモデルをロードします。
with open('train.kdm','rb') as f:
    names=pickle.load(f)
    knownEncodings=pickle.load(f)

#メインループ
while True:
    
    ignore,  unknownFace = cam.read() #カメラから写真をとります。
    
    #画像のなかに顔を認証してエンコードします
    unknownFaceRGB=cv2.cvtColor(unknownFace,cv2.COLOR_RGB2BGR)
    faceLocations=fr.face_locations(unknownFaceRGB)
    unknownEncodings=fr.face_encodings(unknownFaceRGB,faceLocations)
    
    #エンコードされた各顔をAIモデル内の認識された顔と比較するのループです。
    for faceLocation,unknownEncoding in zip(faceLocations,unknownEncodings):
        # ROI: Region of Interest
        top,right,bottom,left=faceLocation
        
        #それぞれの人の顔に枠線を引きます。
        cv2.rectangle(unknownFace,(left,top),(right,bottom),(0,0,255),2)
        name='分からない' #最初は見つけた顔は”分からない”顔と言います。
        
        #顔をAIモデル内の認識された顔と比較する
        matches=fr.compare_faces(knownEncodings,unknownEncoding)
        distances = fr.face_distance(knownEncodings,unknownEncoding)
        
        #一致した場合、人物の顔の正しい名前でラベルを変更します。
        if True in matches:
            bestdistance = 1.0 #最大距離を設定
            #距離ごとに確認します、一致したと一番短く距離を探します
            for distance, match, personname in zip (distances,matches,names):
                # 距離をもっと短いがあれば人の名前を記録します
                if match and distance < bestdistance:
                    name = personname
                    bestdistance = distance

        #顔の上に名前を書きます。距離も表示します。    
        unknownFace=JTex.putText(unknownFace,name + " 距離：{:.2f}".format(bestdistance),(left,top-20),20,(255,0,0))
    
    #画像を表示します
    cv2.imshow('My Faces',unknownFace)
    #停止するため（ｑボタンを押す）機能：
    if cv2.waitKey(1) & 0xff ==ord('q'):
        break
#メモリ解放。
cam.release()
cv2.destroyAllWindows()