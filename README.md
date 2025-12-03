# 📦 MediaPipe Object Detection System

Real-time Object Detection using Google MediaPipe Framework

![alt text](Header.png)

## 📋 Overview

This project implements real-time object detection using Google's MediaPipe framework, offering two modes of operation: live camera detection and Streamlit web interface. MediaPipe provides efficient, production-ready ML solutions optimized for mobile and edge devices. The system can detect and classify 80+ common objects with high accuracy and impressive performance, making it ideal for real-time applications.

## 🚀 Core Technologies

- **MediaPipe**: Google's cross-platform ML framework for live and streaming media
- **EfficientDet-Lite0**: Lightweight object detection model optimized for edge devices
- **OpenCV (cv2)**: Video capture and image processing
- **Streamlit**: Web-based interactive interface (streamlit mode)
- **Python MediaPipe Tasks**: Vision tasks API for object detection
- **NumPy**: Array operations and data manipulation
- **TensorFlow Lite**: Efficient inference engine for edge deployment

## 🎯 Filters & Algorithms

### Object Detection Pipeline

#### 1. **Model Architecture: EfficientDet-Lite0**
- **Backbone**: EfficientNet-B0 for feature extraction
- **BiFPN**: Bidirectional Feature Pyramid Network for multi-scale features
- **Optimization**: Quantized for edge device deployment
- **Model Size**: ~4MB (highly optimized)
- **Input Size**: Variable (automatically handles scaling)

#### 2. **Detection Process**

**Live Camera Mode:**
```python
Frame Capture → RGB Conversion → MediaPipe Image → 
→ Object Detection → Bounding Box Visualization → Display
```

**Streamlit Mode:**
```python
Image Upload → Format Conversion → MediaPipe Processing → 
→ Detection Results → Annotated Image Display
```

#### 3. **Detection Parameters**
- **Score Threshold**: 0.5 (configurable)
  - Only objects with >50% confidence are displayed
  - Reduces false positives
  - Can be adjusted for sensitivity

#### 4. **Visualization Techniques**
- **Bounding Boxes**: Rectangle around detected objects
- **Labels**: Object class name with confidence score
- **Color Coding**: Red boxes and text (customizable)
- **Font**: OpenCV Hershey Plain font
- **Margins**: 10-pixel padding for text readability

### Detectable Objects (80+ COCO Classes)

**Common Categories:**
- **People**: Person
- **Vehicles**: Car, truck, bus, motorcycle, bicycle, airplane, boat
- **Animals**: Dog, cat, bird, horse, cow, elephant, bear, zebra, giraffe
- **Household**: Chair, couch, bed, dining table, toilet, TV, laptop, mouse, keyboard
- **Food**: Banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake
- **Electronics**: Cell phone, remote, keyboard, mouse, laptop, TV, monitor
- **Sports**: Sports ball, tennis racket, baseball bat, skateboard, surfboard
- **And many more...**

## 💡 Applications

### Retail & E-commerce
- **Inventory Management**: Automated product counting and tracking
- **Shelf Monitoring**: Stock level detection and alerts
- **Customer Analytics**: Shopping behavior analysis
- **Checkout Automation**: Self-checkout systems

### Security & Surveillance
- **Intrusion Detection**: Unauthorized person/vehicle detection
- **Asset Tracking**: Monitor valuable equipment
- **Perimeter Security**: Detect objects in restricted areas
- **Parking Management**: Vehicle detection and counting

### Smart Home & IoT
- **Home Automation**: Context-aware smart home control
- **Pet Monitoring**: Track pet activities and behavior
- **Package Detection**: Delivery notification systems
- **Safety Monitoring**: Detect hazardous objects

### Robotics & Automation
- **Robot Navigation**: Object avoidance and path planning
- **Warehouse Automation**: Autonomous picking systems
- **Drone Applications**: Aerial object detection
- **Assembly Line QC**: Product defect detection

### Healthcare & Accessibility
- **Assistive Technology**: Object identification for visually impaired
- **Hospital Asset Tracking**: Medical equipment monitoring
- **Patient Safety**: Fall detection and monitoring
- **Rehabilitation**: Motion and object interaction tracking

### Transportation
- **Traffic Monitoring**: Vehicle counting and classification
- **Parking Systems**: Space occupancy detection
- **Pedestrian Detection**: Crosswalk safety systems
- **Autonomous Vehicles**: Object detection for navigation

## 📦 Installation

```bash
# Install required dependencies
pip install mediapipe opencv-python streamlit numpy

# Download the model (automatic on first run)
# Model: efficientdet_lite0.tflite
```

## 🎮 Usage

### Live Camera Mode

```bash
# Run the camera-based detector
python Object_detector_live_camera.py
```

**Configuration:**
- Set `CAMERA_INDEX` (default: 1, use 0 for built-in webcam)
- Adjust `CAMERA_WIDTH` and `CAMERA_HEIGHT` (default: 640x480)
- Press 'q' to quit

### Streamlit Web Interface

```bash
# Run the web-based detector
streamlit run Object_detector_streamlit.py
```

**Usage:**
1. Upload an image (JPG, JPEG, PNG)
2. View detected objects with bounding boxes
3. See confidence scores for each detection

## ⚙️ Configuration Options

### Camera Settings
```python
CAMERA_INDEX = 1        # Camera device index
CAMERA_WIDTH = 640      # Frame width in pixels
CAMERA_HEIGHT = 480     # Frame height in pixels
```

### Detection Settings
```python
score_threshold = 0.5   # Minimum confidence (0.0 to 1.0)
```

### Visualization Settings
```python
MARGIN = 10             # Bounding box margin
ROW_SIZE = 10           # Text row spacing
FONT_SIZE = 1           # Text font size
FONT_THICKNESS = 1      # Text thickness
TEXT_COLOR = (0, 0, 255)  # Red in BGR
BOX_COLOR = (0, 0, 255)   # Red in BGR
```

## 🔬 Technical Details

### MediaPipe Framework Benefits
- **Optimized Performance**: GPU/CPU acceleration support
- **Cross-Platform**: Runs on desktop, mobile, web, edge devices
- **Production-Ready**: Battle-tested in Google products
- **Lightweight Models**: Optimized for resource-constrained devices
- **Real-time Processing**: Low latency inference

### EfficientDet-Lite0 Specifications
- **Parameters**: ~3.2M parameters
- **FLOPs**: ~0.9 billion floating-point operations
- **Inference Speed**: ~30-60 FPS on CPU (device-dependent)
- **Accuracy**: COCO mAP ~25-27%
- **Precision**: Float16/Int8 quantization support

### Object Detection Output
Each detection includes:
- **Bounding Box**: (origin_x, origin_y, width, height)
- **Category**: Object class name and index
- **Confidence Score**: Probability (0.0 to 1.0)
- **Multiple Detections**: All objects above threshold

## 📝 File Structure

```
[MediaPipe]Object Detection/
├── Object_detector_live_camera.py  # Real-time camera detection
├── Object_detector_streamlit.py    # Web interface version
├── efficientdet_lite0.tflite       # Pre-trained model (downloaded)
└── README.md                        # This file
```

## 🚀 Performance Optimization

### For Live Camera
- Reduce frame resolution for faster processing
- Increase score threshold to show only confident detections
- Use GPU acceleration if available
- Skip frame processing if needed

### For Streamlit
- Compress uploaded images before processing
- Use caching for model loading (`@st.cache_resource`)
- Batch process multiple images efficiently

## ⚠️ Limitations

- **Object Classes**: Limited to 80 COCO dataset classes
- **Small Objects**: May struggle with very small or distant objects
- **Occlusion**: Partially hidden objects may not be detected
- **Lighting**: Performance degrades in poor lighting
- **Similar Objects**: May confuse visually similar items
- **Novel Objects**: Cannot detect objects outside COCO classes

## 🎯 Future Enhancements

- **Custom Model Training**: Detect specific objects for your use case
- **Video File Support**: Process pre-recorded videos
- **Multi-Camera**: Support multiple camera streams
- **Object Tracking**: Track objects across frames
- **Region of Interest**: Focus detection on specific areas
- **Alert System**: Notifications for specific object detections
- **Cloud Integration**: Upload detections to cloud storage
- **Mobile Deployment**: Android/iOS applications

## 🔧 Troubleshooting

### Camera Not Opening
- Check `CAMERA_INDEX` value (try 0, 1, or 2)
- Ensure camera permissions are granted
- Verify camera is not used by another application

### Slow Performance
- Reduce camera resolution
- Increase score threshold
- Close other applications
- Use GPU acceleration if available

### Model Not Found
- Ensure `efficientdet_lite0.tflite` is in correct path
- Check file path in code matches actual location
- Download model manually if needed

## 📚 Resources

- **MediaPipe Documentation**: https://developers.google.com/mediapipe
- **EfficientDet Paper**: https://arxiv.org/abs/1911.09070
- **COCO Dataset**: https://cocodataset.org/
- **MediaPipe Models**: https://developers.google.com/mediapipe/solutions/vision/object_detector

## 📄 License

This project uses MediaPipe which is licensed under Apache 2.0. Check MediaPipe's licensing terms for commercial use.

## 🙏 Acknowledgments

- Google MediaPipe Team for the excellent framework
- TensorFlow Lite for efficient model deployment
- COCO Dataset for object detection training data
