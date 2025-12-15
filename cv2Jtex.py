from PIL import ImageFont, ImageDraw, Image
import cv2
import numpy as np
class JTex:
    def putText(img,text,point,size,color):
        font = ImageFont.truetype('font/ipam.ttc',size)
        img_pil = Image.fromarray(img)
        draw=ImageDraw.Draw(img_pil)
        draw.text(point,text,fill=color,font=font)
        return np.array(img_pil)
        