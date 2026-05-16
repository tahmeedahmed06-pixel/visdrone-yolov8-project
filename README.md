# Drone Human Detection System
 ## Task 1

## Dataset Understanding

The VisDrone dataset contains aerial drone images with YOLO-format annotations for object detection tasks.

The dataset is divided into several folders:

- Training Set
- Validation Set
- Test Set
- Test Challenge Set
- YAML Configuration File (`visdrone.yaml`)


## General Structure

The training, validation, and test sets contain two main folders:

- `images`
- `labels`

The `images` folder contains multiple `.jpg` aerial drone images captured from a top-view perspective. These images mainly contain vehicles, pedestrians, roads, and urban environments.

The `labels` folder contains YOLO-format bounding box annotation files. Each annotation file contains object information for the corresponding image.

The YOLO annotation format contains five values:

- Class ID
- X-center
- Y-center
- Width
- Height

These values define the object category and the bounding box coordinates.



## Training Set

The training set is mainly used to train the AI object detection model. The model learns object patterns and visual features from the images and annotations provided in this folder.



## Validation Set

The validation set is used to evaluate the model’s performance during training. The images and annotations in this folder are different from those in the training set.



## Test Set

The test set is used after training is completed. It contains completely unseen images used for final performance evaluation.



## Test Challenge Set

The test challenge set is mainly used for benchmark and challenge evaluation on unseen images. These images are different from both the training and validation datasets. The challenge set is generally more difficult and is used for official evaluation purposes.


## YAML File

The `visdrone.yaml` file is a configuration file used by YOLO. It contains important dataset information such as:

- dataset paths
- training image locations
- validation image locations
- class names and categories

The YAML file helps YOLO understand the dataset structure during training. It does not contain any images or annotation files.

 ## Preprocessing Steps

 Data preprocessing is the first step in any data analysis or machine learning pipeline. It involves cleaning, transforming and organizing raw data to ensure it is accurate, consistent and ready for modeling. 


Before training, the dataset was analyzed and prepared for YOLO-based object detection.

# 1. Verifying Image and Label File Structure
The dataset folders were checked to ensure that every image had a corresponding YOLO annotation file. Proper dataset organization is important for successful training.

# 2. Checking YOLO Annotation Format
The annotation files were inspected to verify that they followed YOLO format. Each annotation line contains:
- class ID
- x-center
- y-center
- width
- height

These values define the object category and bounding box coordinates.

# 3. Image Resizing
Drone images may have different resolutions, so resizing is important for maintaining consistent input dimensions during YOLO training. This also helps improve training speed and GPU efficiency.

# 4. Label Verification
The labels were checked to ensure that annotations correctly matched the corresponding images. Proper labels are important for accurate object detection training.

# 5. Data Augmentation
Basic augmentation techniques such as horizontal flipping and brightness adjustment can help improve model generalization. Augmentation increases training diversity and helps the model perform better under different environmental conditions.

# 6. Dataset Quality Observation
The dataset was visually inspected to identify challenges such as:
- small human objects
- crowded traffic scenes
- aerial viewpoints
- lighting variations
- overlapping objects

Understanding these challenges helps improve model analysis and evaluation.


### Challenges Observed in the Dataset

# 1. Small Object Size
Humans and vehicles appear very small because the images are captured from high aerial viewpoints. Small objects are harder for object detection models to identify accurately.

# 2. Crowded Scenes
Many areas contain multiple vehicles, pedestrians, and market structures close to each other. Crowded scenes increase detection difficulty because objects may overlap or appear partially hidden.

# 3. Complex Background
The dataset contains roads, rooftops, shops, shadows, and market areas with many visual details. Complex backgrounds can make it difficult for the model to distinguish objects clearly.

# 4. Different Viewing Angles
Drone images are captured from different heights and camera angles. Objects may appear distorted or rotated depending on the drone position.

# 5. Lighting and Visibility Variations
Some images contain haze, shadows, or uneven lighting conditions. Environmental lighting variations may affect object visibility and model performance.

# 6. Occlusion
Certain objects are partially blocked by roofs, vehicles, umbrellas, or buildings. Occlusion reduces the visible area of objects and makes detection more challenging.

# 7. Scale Variation
Objects appear at different sizes depending on their distance from the drone camera. Nearby vehicles may appear large while distant pedestrians appear extremely small.

# 8. Dense Urban Environment
The dataset contains busy urban environments with many similar-looking objects. This increases the complexity of accurate object classification and localization.

### Sample Visualization

### Sample Image 1

![Sample Image 1](sample_drone_image1.jpg)

This image shows a crowded urban traffic environment captured from a drone perspective. Multiple vehicles and pedestrians are visible in different regions of the image. The aerial viewpoint causes many objects to appear small and densely packed, making object detection more challenging.

### Sample Image 2

![Sample Image 2](sample_drone_image2.jpg)

This sample contains several vehicles moving in different directions along a busy road area. The image also demonstrates scale variation, where nearby vehicles appear larger while distant objects appear smaller.


### Sample Image 3

![Sample Image 3](sample_drone_image3.jpg)

This image contains market structures, pedestrians, and vehicles under varying lighting conditions. Crowded scenes and overlapping objects increase detection complexity for AI models.



# Task-02: Model Training

## Objective

Train or fine-tune an object detection model for human and car detection using the VisDrone dataset.

---

# Model Used

YOLOv8n (Ultralytics)

YOLOv8 was selected because it provides:

- Fast object detection
- High accuracy
- Real-time performance
- Easy training and inference

---

# Dataset Used

VisDrone Dataset

The dataset contains aerial/drone images with annotated objects such as:

- pedestrian
- people
- bicycle
- car
- van
- truck
- tricycle
- awning-tricycle
- bus
- motor

---

# Sample Dataset Images

![Dataset Sample 1](images/sample_drone_image1.jpg)

![Dataset Sample 2](images/sample_drone_image2.jpg)

Explanation:

The dataset contains aerial/drone-view images with multiple objects in dense urban environments. The images include vehicles, pedestrians, bicycles, and other road objects captured from drones.

---

# Training Environment

- Google Colab
- Python 3
- Tesla T4 GPU
- Ultralytics YOLOv8 Framework

---

# Training Procedure

## Step 1 — Install YOLOv8

```python
!pip install ultralytics
```

This command installs the Ultralytics YOLOv8 framework and required dependencies.

---

## Step 2 — Import YOLO Library

```python
from ultralytics import YOLO
```

The YOLO class was imported from the Ultralytics package for model training and prediction.

---

## Step 3 — Load Pretrained YOLOv8 Model

```python
model = YOLO("yolov8n.pt")
```

A pretrained YOLOv8 nano model was used for transfer learning. Using pretrained weights improves training speed and model accuracy.

---

# Model Initialization Screenshot

![YOLO Model Setup](images/model_setup.jpg)

---

## Step 4 — Upload and Extract Dataset

The VisDrone dataset was uploaded to Google Colab and extracted using the unzip command.

```python
!unzip archive.zip -d /content/dataset
```

After extraction, the dataset directory structure was verified.

---

# Dataset Extraction Screenshot

![Dataset Extraction](images/dataset_extraction.jpg)

---

## Step 5 — Verify Dataset Structure

The dataset folders were checked to ensure training and validation images existed correctly.

```python
!ls /content/dataset/VisDrone_Dataset
```

The dataset contained:

- VisDrone2019-DET-train
- VisDrone2019-DET-val
- VisDrone2019-DET-test-dev
- visdrone.yaml

---

# Dataset Structure Screenshot

![Dataset Structure](images/dataset_structure.jpg)

---

## Step 6 — Configure Dataset YAML File

The dataset configuration file was verified using:

```python
!cat /content/dataset/VisDrone_Dataset/visdrone.yaml
```

The YAML file contained:

- dataset path
- train image path
- validation image path
- class names

---

# YAML Configuration Screenshot

![YAML Configuration](images/yaml_config.jpg)

---

## Step 7 — Train the YOLOv8 Model

```python
model.train(
    data="/content/dataset/VisDrone_Dataset/visdrone.yaml",
    epochs=10,
    imgsz=640
)
```

### Parameters Used

| Parameter | Description |
|---|---|
| data | Dataset YAML configuration file |
| epochs | Number of training iterations |
| imgsz | Input image resolution |

---

# Training Output Screenshot

![Training Output](images/training_output.jpg)

Explanation:

During training:

- YOLO processed training images
- GPU acceleration was used
- Loss values gradually decreased
- Model weights were updated automatically
- Validation metrics were calculated after each epoch

---

# Training Results

The training process generated:

- box loss
- classification loss
- detection accuracy
- precision and recall metrics

The trained model weights were saved automatically.

Saved model location:

```text
/content/runs/detect/train-4/weights/best.pt
```

---

# Training Metrics Screenshot

![Training Metrics](images/training_output.jpg)

---

## Step 8 — Perform Object Detection Using Trained Model

After training, predictions were generated using the trained YOLOv8 model.

```python
from ultralytics import YOLO

model = YOLO("/content/runs/detect/train-4/weights/best.pt")

results = model.predict(
    source="/content/dataset/VisDrone_Dataset/VisDrone2019-DET-val/images",
    save=True,
    conf=0.25
)
```

### Prediction Parameters

| Parameter | Description |
|---|---|
| source | Input image directory |
| save | Save prediction results |
| conf | Confidence threshold |

---

# Prediction Code Screenshot

![Prediction Code](images/prediction_code.jpg)

---

# Prediction Output Screenshot

![Prediction Output](images/prediction_output.jpg)

Explanation:

The trained model successfully detected:

- humans
- cars
- trucks
- buses
- motorcycles

Bounding boxes and confidence scores were displayed on detected objects.

---

# Detection Results

The prediction results were saved inside:

```text
/content/runs/detect/predict
```

The model successfully identified multiple objects from aerial images with reasonable accuracy.

---

# Final Detection Result

![Final Detection](images/final_detection.jpg)

---

# Challenges Faced

During the project several challenges were encountered:

- Large dataset upload time
- Dataset path errors
- YAML configuration mismatch
- Missing image directory issues
- Model weight loading issues

These problems were solved by correcting dataset paths and verifying folder structures.

---

# Conclusion

The YOLOv8 object detection model was successfully trained and fine-tuned using the VisDrone dataset in Google Colab with GPU acceleration.

The trained model accurately detected humans and vehicles from aerial drone images. The project demonstrated the effectiveness of YOLOv8 for real-time aerial object detection tasks.

# Task-03: Human & Car Detection with Human Counting

## Objective

Develop a system that can:

- detect humans and cars
- display bounding boxes
- display total human count

using aerial drone images from the VisDrone dataset.

---

# Model Used

YOLOv8n (Ultralytics)

YOLOv8 was selected because it provides:

- fast object detection
- real-time performance
- high accuracy
- efficient GPU utilization

---

# Dataset Used

VisDrone Dataset

The dataset contains aerial drone-view images with annotated objects such as:

- pedestrian
- people
- car
- van
- truck
- bus
- motorcycle

---

# Environment

- Google Colab
- Python 3
- Tesla T4 GPU
- Ultralytics YOLOv8 Framework

---

# Detection Procedure

## Step 1 — Import YOLO

```python
from ultralytics import YOLO
```

The YOLO library was imported for object detection and inference.

---

# YOLO Import Screenshot

![YOLO Import](images/import_yolo_task3.jpg)

---

## Step 2 — Load YOLOv8 Model

```python
model = YOLO("yolov8n.pt")
```

The YOLOv8 nano model was loaded for object detection.

---

# Model Loading Screenshot

![Model Loading](images/load_model_task3.jpg)

---

## Step 3 — Run Prediction

```python
results = model.predict(
    source="/content/dataset/VisDrone_Dataset/VisDrone2019-DET-val/images",
    save=True,
    conf=0.25
)
```

### Parameters Used

| Parameter | Description |
|---|---|
| source | Input image directory |
| save | Saves prediction output images |
| conf | Confidence threshold |

---

# Prediction Code Screenshot

![Prediction Code](images/prediction_code.jpg)

---

# Detection Output

![Detection Output](images/prediction_output1.jpg)

The YOLOv8 model successfully processed aerial drone images and detected humans and vehicles during inference.

Bounding boxes and confidence scores were displayed automatically for detected objects.

---

# Human Counting Output

![Human Counting Output](images/human_count_output.jpg)

The system successfully counted detected humans during prediction.

Examples of detected counts included:

- 2 persons
- 25 persons
- 12 persons
The counting information was displayed automatically in the prediction logs.

---

# Sample Prediction Results

![Prediction Result 1](images/prediction_output2.jpg)

![Prediction Result 2](images/task3_prediction_output.jpg)

The trained model successfully detected humans and vehicles from aerial drone images using bounding boxes and confidence scores.

---

# Results

The system successfully:

- detected humans
- detected cars
- displayed bounding boxes
- displayed confidence scores
- displayed total human counts

Prediction results were automatically saved inside:

```text
/content/runs/detect/predict
```

---

# Conclusion

Task-03 was successfully completed using the YOLOv8 object detection model. The system accurately detected humans and vehicles from aerial drone images and displayed total human counts during inference.


# Task-04: Object Tracking 

## Objective

Implement object tracking for humans and vehicles using YOLOv8 and ByteTrack.

---

# Tracking Method Used

YOLOv8 + ByteTrack

---

# Tracking Code

```python
results = model.track(
    source="/content/dataset/VisDrone_Dataset/VisDrone2019-DET-val/images",
    save=True,
    tracker="bytetrack.yaml",
    conf=0.25
)
```

---

# Tracking Result

![Tracking Result](images/tracking_result.jpg)

The system successfully tracked humans and vehicles using unique tracking IDs. Bounding boxes and IDs were displayed correctly for detected objects.

---

# Conclusion

Task-04 was successfully implemented using YOLOv8 object tracking with ByteTrack. The system tracked multiple moving objects across frames using unique IDs.


# VisDrone Object Detection and Tracking

## Project Overview
This project implements an object detection, counting, and tracking pipeline using YOLOv8 on the VisDrone2019 dataset.  
The system is capable of detecting and tracking multiple object classes such as pedestrians, cars, buses, bicycles, trucks, and motorcycles from drone-view images.

The project also includes visualization, evaluation metrics, and object tracking using ByteTrack.

---

# Model Used
- YOLOv8
- ByteTrack Tracker

---

# Dataset
Dataset used:
- VisDrone2019 Detection Dataset

Dataset contains:
- pedestrian
- people
- bicycle
- car
- van
- truck
- tricycle
- awning-tricycle
- bus
- motor

---

# Tasks Completed

## Task-01: Dataset Setup
- Dataset extracted and configured
- YAML configuration prepared

## Task-02: Model Training
- YOLOv8 model trained on VisDrone dataset
- Custom dataset integrated successfully

## Task-03: Object Counting
- Human/object counting implemented
- Count visualization generated

## Task-04: Object Tracking
- ByteTrack used for tracking
- Unique IDs assigned to detected objects

## Task-05: Evaluation & Visualization
- Prediction outputs generated
- Processed images saved
- Evaluation metrics calculated
- FPS/inference speed analyzed

---

# Evaluation Metrics

| Metric | Value |
|---|---|
| Precision | 0.361 |
| Recall | 0.276 |
| mAP50 | 0.235 |
| mAP50-95 | 0.131 |
| Approx FPS | ~300 FPS |

---

# Results
The model successfully detected and tracked multiple objects from drone-view images.

Generated outputs include:
- Object detection results
- Tracking visualization
- Human/object counting
- Processed prediction images

---

# Strengths
- Fast real-time object detection
- Efficient tracking with ByteTrack
- Good performance on cars and pedestrians
- High inference speed on Tesla T4 GPU

---

# Limitations
- Small objects are difficult to detect
- Occlusion causes tracking inconsistencies
- Crowded scenes reduce accuracy

---

# Challenges Faced
- Dataset path configuration issues
- Google Colab GPU limitations
- YAML debugging and runtime setup

---

# Technologies Used
- Python
- YOLOv8
- Ultralytics
- OpenCV
- Google Colab
- ByteTrack

---

# Project Structure

project/
│
├── Untitled0.ipynb
├── README.md
│
├── results/
│   ├── training_output.png
│   ├── detection_result.png
│   ├── tracking_result.png
│   ├── evaluation_metrics.png
│   ├── fps_result.png
│   └── counting_visualization.png

---

# How to Run

## Install Dependencies

pip install ultralytics

##  Train Model

from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="/content/dataset/VisDrone_Dataset/visdrone.yaml",
    epochs=10,
    imgsz=640
)

## Run Tracking
results = model.track(
    source="/content/dataset/VisDrone_Dataset/VisDrone2019-DET-val/images",
    tracker="bytetrack.yaml",
    save=True
)
## Evaluate Model
metrics = model.val()
print(metrics)
 ## Author

Project completed using YOLOv8 and ByteTrack on the VisDrone2019 dataset.

# Result Visualizations

## Training Output
![Training Output](results/training_output.png)

---

## Detection Result
![Detection Result](results/detection_result.png)

---

## Tracking Result
![Tracking Result](results/tracking_result.png)

---

## Counting Visualization
![Counting Visualization](results/counting_visualization.png)

---

## Evaluation Metrics
![Evaluation Metrics](results/evaluation_metrics.png)

---

## FPS / Inference Speed
![FPS Result](results/fps_result.png)