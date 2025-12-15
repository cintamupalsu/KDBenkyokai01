#カメラのライブラリー
import cv2
#カメラ設定
cam=cv2.VideoCapture(0)
#メインループ
while True:
    #カメラから画像を撮る
    ignore, frame= cam.read()
    #撮った画像を表示する
    cv2.imshow('My Faces',frame)
    #停止するため（ｑボタンを押す）機能：
    if cv2.waitKey(1) & 0xff ==ord('q'):
        #止まる前に最後の撮った写真を保存します。
        cv2.imwrite('picture.jpg',frame)
        break
#メモリ解放。
cam.release()
cv2.destroyAllWindows()