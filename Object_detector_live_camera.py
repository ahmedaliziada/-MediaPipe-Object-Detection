import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

CAMERA_INDEX= 1
CAMERA_WIDTH= 640
CAMERA_HEIGHT= 480

# Visualization Techniques
MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (0, 0, 255) 
BOX_COLOR = (0, 0, 255)  # green


def visualize(image,detection_result) -> np.ndarray:
  """Draws bounding boxes on the input image and return it.
  Args:
    image: The input RGB image.
    detection_result: The list of all "Detection" entities to be visualize.
  Returns:
    Image with bounding boxes.
  """
  for detection in detection_result.detections:
    # Draw bounding_box
    bbox = detection.bounding_box
    start_point = bbox.origin_x, bbox.origin_y
    end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
    cv2.rectangle(image, start_point, end_point, TEXT_COLOR, 3)

    # Draw label and score
    category = detection.categories[0]
    category_name = category.category_name
    probability = round(category.score, 2)
    result_text = category_name + ' (' + str(probability) + ')'
    text_location = (MARGIN + bbox.origin_x,
                     MARGIN + ROW_SIZE + bbox.origin_y)
    cv2.putText(image, result_text, text_location, cv2.FONT_HERSHEY_PLAIN,
                FONT_SIZE, TEXT_COLOR, FONT_THICKNESS)

  return image


# ===============Setup Mediapipe===============
print("Loading MediaPipe Model ...")
base_options = python.BaseOptions(model_asset_path=r'efficientdet_lite0.tflite')
options = vision.ObjectDetectorOptions(base_options=base_options,
                                       score_threshold=0.5)
detector = vision.ObjectDetector.create_from_options(options)
print("Model Loaded Successfully.")

## ===============Open camera==================
print("Starting Camera...")
cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_AVFOUNDATION)
time.sleep(1)


if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

print('Camera Warming Up ...')
for i in range(10):
    cap.read()
    time.sleep(0.1)
    
print("Camera is Ready!")
print("\n====Controls====")
print('Press "q" to Quit')
print("================\n")


## =============== Main APP ==================

cv2.namedWindow("Object Detector", cv2.WINDOW_NORMAL)

frame_count = 0

while True:
    ret, frame = cap.read()
    
    if not ret or frame is None:
        print("Error: Could not read frame.")
        continue
    
    
    frame_count += 1
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB,data = rgb_frame)
    
    detection_result = detector.detect(mp_frame)
    
    annotated_frame = visualize(rgb_frame.copy(), detection_result)
    
    display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
    
    cv2.putText(display_frame, f'Frame: {frame_count}', (10,30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    num_objs = len(detection_result.detections)
    
    cv2.putText(display_frame, f'Objects Detected: {num_objs}', (10,60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    cv2.imshow("Object Detector", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print('Exiting ...')
        break



## Cleanup
cap.release()
cv2.destroyAllWindows()
print(f'\nTotal Frames Processed: {frame_count}')
print('Done')