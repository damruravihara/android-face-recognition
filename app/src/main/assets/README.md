# Required Assets

This Face Recognition app requires two TensorFlow Lite models to function correctly.
Please download the following models and place them in this directory (`app/src/main/assets`):

1.  **`MobileFaceNet.tflite`**
    *   For Face Recognition (Embedding generation).
    *   Standard MobileFaceNet model (Input: 112x112).

2.  **`FaceAntiSpoofing.tflite`** (or `fas_model.tflite`)
    *   For Face Anti-Spoofing (Liveness detection).
    *   e.g., MiniFASNet (Input: 256x256).
    *   Note: You may need to update `AntiSpoofing.java` constants if your model uses a different input size (e.g., 80x80).
    *   For this implementation, the code expects the file name `FaceAntiSpoofing.tflite`.

## Note
If these files are missing, the app will initialize with empty models and may crash or fail to recognize faces.
