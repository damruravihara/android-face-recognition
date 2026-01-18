package com.example.facerecognition;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Rect;
import android.os.Bundle;
import android.util.Base64;
import android.util.Log;
import android.widget.Button;
import android.widget.EditText;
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
import java.io.ByteArrayOutputStream;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class RegisterActivity extends AppCompatActivity {
    private static final String TAG = "RegisterFace";
    private static final int PERMISSION_REQUEST_CODE = 11;

    private PreviewView previewView;
    private GraphicOverlay graphicOverlay;
    private Button btnSaveFace;
    private TextView tvStatus;
    private EditText etName;

    private ExecutorService cameraExecutor;
    private FaceClassifier faceClassifier;
    private AntiSpoofing antiSpoofing;
    private FaceDao faceDao;

    // Volatile as it is accessed by background analysis thread and UI thread
    private volatile Face currentFace = null;
    private volatile Bitmap currentBitmap = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_register);

        previewView = findViewById(R.id.previewView);
        graphicOverlay = findViewById(R.id.graphicOverlay);
        btnSaveFace = findViewById(R.id.btnSaveFace);
        tvStatus = findViewById(R.id.tvStatus);
        etName = findViewById(R.id.etName);

        cameraExecutor = Executors.newSingleThreadExecutor();

        AppDatabase db = Room.databaseBuilder(getApplicationContext(),
                AppDatabase.class, "face_db").allowMainThreadQueries().build();
        faceDao = db.faceDao();

        try {
            faceClassifier = new FaceClassifier(this);
            antiSpoofing = new AntiSpoofing(this);
        } catch (Exception e) {
            Log.e(TAG, "Error initializing ML models", e);
            tvStatus.setText("Model Error!");
        }

        btnSaveFace.setOnClickListener(v -> saveCurrentFace());

        if (allPermissionsGranted()) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSION_REQUEST_CODE);
        }
    }

    private void saveCurrentFace() {
        String name = etName.getText().toString().trim();
        if (name.isEmpty()) {
            Toast.makeText(this, "Enter a name first!", Toast.LENGTH_SHORT).show();
            return;
        }

        if (currentFace == null || currentBitmap == null) {
            Toast.makeText(this, "No face detected!", Toast.LENGTH_SHORT).show();
            return;
        }

        // Process logic on background executor to avoid UI freeze
        cameraExecutor.execute(() -> {
            try {
                // Crop
                Rect bounds = currentFace.getBoundingBox();
                 if (bounds.left < 0 || bounds.top < 0 || 
                    bounds.right > currentBitmap.getWidth() || bounds.bottom > currentBitmap.getHeight()) {
                    runOnUiThread(() -> Toast.makeText(this, "Face out of bounds", Toast.LENGTH_SHORT).show());
                    return;
                }
                
                Bitmap faceBitmap = Bitmap.createBitmap(currentBitmap, 
                        bounds.left, bounds.top, bounds.width(), bounds.height());

                // Spoof Check
                float score = antiSpoofing.getLivenessScore(faceBitmap);
                if (!antiSpoofing.isLive(score)) {
                    runOnUiThread(() -> Toast.makeText(this, "Spoof Detected! Cannot register.", Toast.LENGTH_LONG).show());
                    return;
                }

                // Generate Embedding
                float[] embedding = faceClassifier.getEmbedding(faceBitmap);
                
                // Duplicate Check
                List<FaceEntity> allFaces = faceDao.getAll();
                FaceClassifier.RecognizedFace existingFace = faceClassifier.recognize(embedding, allFaces);
                
                if (existingFace != null) {
                     runOnUiThread(() -> Toast.makeText(this, "Face already registered as: " + existingFace.name, Toast.LENGTH_LONG).show());
                     return;
                }

                String embStr = FaceClassifier.floatArrayToString(embedding);
                String base64Image = bitmapToBase64(faceBitmap);

                FaceEntity entity = new FaceEntity(name, embStr, base64Image);
                faceDao.insert(entity);

                runOnUiThread(() -> {
                    Toast.makeText(this, "Face Registered Successfully!", Toast.LENGTH_SHORT).show();
                    finish(); // Close activity go back to home
                });
            } catch (Exception e) {
                e.printStackTrace();
            }
        });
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
        
        // Use Back Camera as default for better quality registration usually, user requested back camera support recently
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
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE) // Accurate for registration
                .setContourMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .build();
        
        FaceDetection.getClient(options).process(image)
                .addOnSuccessListener(faces -> {
                    if (!faces.isEmpty()) {
                        // Just take the first face for registration
                        currentFace = faces.get(0);
                        currentBitmap = bitmap; // Keep ref to latest bitmap
                        
                        graphicOverlay.clear();
                        FaceBoxGraphic graphic = new FaceBoxGraphic(graphicOverlay, currentFace, "Register Me", true, 1.0f);
                        graphicOverlay.add(graphic);
                        
                        tvStatus.setText("Face Detected. Ready to Save.");
                    } else {
                        currentFace = null;
                        graphicOverlay.clear();
                        tvStatus.setText("No Face Detected");
                    }
                })
                .addOnCompleteListener(task -> imageProxy.close());
    }

    private String bitmapToBase64(Bitmap bitmap) {
        ByteArrayOutputStream byteArrayOutputStream = new ByteArrayOutputStream();
        bitmap.compress(Bitmap.CompressFormat.JPEG, 100, byteArrayOutputStream);
        byte[] byteArray = byteArrayOutputStream.toByteArray();
        return Base64.encodeToString(byteArray, Base64.DEFAULT);
    }

    private boolean allPermissionsGranted() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
    }
}
