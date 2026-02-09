package com.example.facerecognition.ml;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import org.tensorflow.lite.Interpreter;

public class AntiSpoofing {
    private static final String MODEL_FILE = "FaceAntiSpoofing.tflite";
    private static final int INPUT_SIZE = 256;
    private Interpreter interpreter;

    public AntiSpoofing(Context context) {
        try {
            interpreter = new Interpreter(loadModelFile(context, MODEL_FILE));
        } catch (Exception e) {
            e.printStackTrace();
            // Fallback or handle missing model
            interpreter = null;
        }
    }

    public boolean isModelLoaded() {
        return interpreter != null;
    }

    private MappedByteBuffer loadModelFile(Context context, String modelFile) throws IOException {
        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(modelFile);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    public float getLivenessScore(Bitmap bitmap) {
        if (interpreter == null) {
            android.util.Log.e("AntiSpoofing", "Model not initialized! Returning Fake score.");
            return 0.0f; // Fail safe: Assume fake if no model
        }

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);
        ByteBuffer input = convertBitmapToByteBuffer(resized);
        
        // Output format depends on the specific FAS model. 
        // Common is [1, 3] (Live, Print, Video) or [1, 2] (Spoof, Real).
        // Let's assume [1, 2]. Index 1 is Real score.
        // Model returns [1, 8]
        float[][] output = new float[1][8]; 
        interpreter.run(input, output);
        
        // Debugging: Print all scores to understand the model
        StringBuilder sb = new StringBuilder("FAS Scores: ");
        for(float f : output[0]) sb.append(String.format("%.4f ", f));
        android.util.Log.d("AntiSpoofing", sb.toString());
        
        // The model output interpretation:
        // Many FAS models return spoof probability, where higher = more likely spoof
        // So we return (1 - spoofScore) to get liveness score
        // If your model returns liveness directly, remove the inversion
        float spoofScore = output[0][0];
        float livenessScore = 1.0f - spoofScore;
        android.util.Log.d("AntiSpoofing", "Spoof: " + spoofScore + ", Liveness: " + livenessScore);
        return livenessScore;
    }

    public boolean isLive(float score) {
        // Lower threshold to reduce false positives during registration
        // Adjust this value based on your testing (0.3 = more permissive)
        return score > 0.3f;
    }

    private ByteBuffer convertBitmapToByteBuffer(Bitmap bitmap) {
        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(4 * 1 * INPUT_SIZE * INPUT_SIZE * 3);
        byteBuffer.order(ByteOrder.nativeOrder());
        int[] intValues = new int[INPUT_SIZE * INPUT_SIZE];
        bitmap.getPixels(intValues, 0, bitmap.getWidth(), 0, 0, bitmap.getWidth(), bitmap.getHeight());
        int pixel = 0;
        for (int i = 0; i < INPUT_SIZE; ++i) {
            for (int j = 0; j < INPUT_SIZE; ++j) {
                final int val = intValues[pixel++];
                // Normalize 0-255 to 0-1 or specific model requirement.
                // Assuming 0-1 for this example.
                byteBuffer.putFloat(((val >> 16) & 0xFF) / 255.0f);
                byteBuffer.putFloat(((val >> 8) & 0xFF) / 255.0f);
                byteBuffer.putFloat((val & 0xFF) / 255.0f);
            }
        }
        return byteBuffer;
    }
}
