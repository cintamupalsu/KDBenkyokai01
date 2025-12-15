import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


model_path = 'aimodel\\efficientdet_lite0.tflite'
BaseOption = mp.tasks.BaseOptions
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.ObjectDetectorOptions(base_options=base_options,
                                       score_threshold=0.5)


detector = vision.ObjectDetector.create_from_options(options)

image = mp.Image.create_from_file('images\\20191115113637.jpg')
detection_result = detector.detect(image)
print(detection_result)