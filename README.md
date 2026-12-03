# Aerial Bird vs Drone Image Classification

## Project overview
This project builds a deep-learning image classifier that predicts whether an aerial image contains a **bird** or a **drone**. The intended applications described in the project brief include aerial safety, wildlife monitoring, and surveillance.

## Dataset
The supplied archives are for **classification**. Their folder names provide the image labels (`bird` and `drone`).

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

All 3,319 images were checked: JPEG format, 416 × 416 pixels, readable, and no exact duplicate files were detected across splits. The test split must remain unused during training and model selection.

## Method
1. Check folder labels and inspect sample images.
2. Resize images for classification and normalize pixels to `[0, 1]`.
3. Apply random flip, rotation, zoom, brightness, and crop to training batches only.
4. Train a custom CNN baseline for 50 epochs; save the best validation checkpoint.
5. Train a MobileNetV2 transfer-learning model and compare validation results.
6. Evaluate both models on the held-out test set and compare results.
7. Build a Streamlit upload interface for image classification.

YOLO detection is an optional extension. It requires a separate dataset with bounding-box annotation files; it is not performed by the current classification archives.

## Run in Google Colab
1. Upload the three ZIP archives to `MyDrive/Aerial_Object_Detection_YOLO`.
2. Open `notebooks/01_data_preparation_and_custom_cnn.ipynb` in Colab.
3. Run cells from top to bottom. The notebook trains the custom CNN and MobileNetV2, then evaluates both on the test set.
4. Best model checkpoints, CSV training logs, comparison table, and confusion-matrix image are saved in the Drive folder.

## Run the Streamlit app locally
1. Download `mobilenetv2_best.keras` from the Google Drive project folder and place it in `models/`.
2. In PowerShell opened in this project folder, create a short-path environment with `py -m venv C:\Users\MAYUR\Documents\Codex\.venvs\birds`.
3. Install app dependencies with `C:\Users\MAYUR\Documents\Codex\.venvs\birds\Scripts\python.exe -m pip install -r requirements.txt`.
4. Start the app with `C:\Users\MAYUR\Documents\Codex\.venvs\birds\Scripts\python.exe -m streamlit run app.py`.
5. Upload a JPG, JPEG, or PNG image to see the predicted class and confidence.

## Repository layout
```text
Aerial_Bird_Drone_Project/
├── README.md
├── app.py
├── requirements.txt
├── requirements-notebook.txt
├── .gitignore
├── models/
│   └── README.md
├── notebooks/
│   └── 01_data_preparation_and_custom_cnn.ipynb
├── docs/
│   └── video_script.md
└── results/
    └── (add plots and report after evaluation)
```

## Results
Both models completed 50 training epochs. Final evaluation used the held-out 215-image test split.

| Model | Test accuracy | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|
| Custom CNN | 86.51% | 86.51% | 86.51% | 86.46% |
| MobileNetV2 | 98.60% | 98.61% | 98.60% | 98.60% |

Confusion matrices (rows = actual class, columns = predicted class; order: bird, drone):

- Custom CNN: `[[109, 12], [17, 77]]`
- MobileNetV2: `[[120, 1], [2, 92]]`

MobileNetV2 performed better on this test split. This result describes the supplied dataset split and does not guarantee performance on every new image. The best checkpoints, comparison table, confusion-matrix image, and training logs are saved in Drive.

## Video checklist
Use `docs/video_script.md` as the narration outline. Show the dataset folder structure, data checks, training progress, test metrics, confusion matrices, and the Streamlit app demo.
