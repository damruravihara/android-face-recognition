package com.example.facerecognition;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Rect;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;
import android.widget.Toast;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.room.Room;
import com.example.facerecognition.database.AppDatabase;
import com.example.facerecognition.database.FaceDao;
import com.example.facerecognition.database.FaceEntity;
import com.example.facerecognition.ml.AntiSpoofing;
import com.example.facerecognition.ml.FaceClassifier;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class RecognitionActivity extends AppCompatActivity {
    private static final String TAG = "Recognition";
    private static final int PERMISSION_REQUEST_CODE = 12;

    private PreviewView previewView;
    private GraphicOverlay graphicOverlay;
    private TextView tvStatus;

    private ExecutorService cameraExecutor;
    private FaceClassifier faceClassifier;
    private AntiSpoofing antiSpoofing;
    private FaceDao faceDao;
    private List<FaceEntity> registeredFaces;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_recognition);

        previewView = findViewById(R.id.previewView);
        graphicOverlay = findViewById(R.id.graphicOverlay);
        tvStatus = findViewById(R.id.tvStatus);

        cameraExecutor = Executors.newSingleThreadExecutor();

        AppDatabase db = Room.databaseBuilder(getApplicationContext(),
                AppDatabase.class, "face_db").allowMainThreadQueries().build();
        faceDao = db.faceDao();
        registeredFaces = faceDao.getAll();

        try {
            faceClassifier = new FaceClassifier(this);
            antiSpoofing = new AntiSpoofing(this);
        } catch (Exception e) {
            Log.e(TAG, "Error initializing ML models", e);
            tvStatus.setText("Error loading models!");
        }

        if (allPermissionsGranted()) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSION_REQUEST_CODE);
        }
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture = ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                bindPreview(cameraProvider);
            } catch (ExecutionException | InterruptedException e) {
                Log.e(TAG, "Camera connection failed", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindPreview(ProcessCameraProvider cameraProvider) {
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(previewView.getSurfaceProvider());

        CameraSelector cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA;

        ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build();

        imageAnalysis.setAnalyzer(cameraExecutor, this::analyzeImage);

        try {
            cameraProvider.unbindAll();
            cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
        } catch (Exception e) {
            Log.e(TAG, "Use case binding failed", e);
        }
    }

    @androidx.annotation.OptIn(markerClass = androidx.camera.core.ExperimentalGetImage.class)
    private void analyzeImage(ImageProxy imageProxy) {
        @SuppressWarnings("UnsafeOptInUsageError")
        Bitmap bitmap = imageProxy.toBitmap();
        if (bitmap == null) {
            imageProxy.close();
            return;
        }

        graphicOverlay.setCameraInfo(bitmap.getWidth(), bitmap.getHeight());
        InputImage image = InputImage.fromBitmap(bitmap, 0);

        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setContourMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .build();

        FaceDetection.getClient(options).process(image)
                .addOnSuccessListener(faces -> processFaces(faces, bitmap))
                .addOnFailureListener(e -> Log.e(TAG, "Face detection failed", e))
                .addOnCompleteListener(task -> imageProxy.close());
    }

    private void processFaces(List<Face> faces, Bitmap originalBitmap) {
        graphicOverlay.clear();

        for (Face face : faces) {
            Rect bounds = face.getBoundingBox();
            if (bounds.left < 0 || bounds.top < 0 || 
                bounds.right > originalBitmap.getWidth() || bounds.bottom > originalBitmap.getHeight()) {
                continue;
            }

            Bitmap faceBitmap = Bitmap.createBitmap(originalBitmap, 
                    bounds.left, bounds.top, bounds.width(), bounds.height());

            // 1. Anti-Spoofing
            float livenessScore = antiSpoofing.getLivenessScore(faceBitmap);
            boolean isReal = antiSpoofing.isLive(livenessScore);

            String name = "Unknown";
            
            if (isReal) {
                float[] embedding = faceClassifier.getEmbedding(faceBitmap);
                FaceClassifier.RecognizedFace match = faceClassifier.recognize(embedding, registeredFaces);
                if (match != null) {
                    name = match.name;
                }
            } else {
                 name = "Fake Face";
            }

            graphicOverlay.add(new FaceBoxGraphic(graphicOverlay, face, name, isReal, livenessScore));
        }
    }

    private boolean allPermissionsGranted() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
    }
}
