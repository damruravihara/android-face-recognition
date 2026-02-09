package com.example.facerecognition.ml;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import com.example.facerecognition.database.FaceEntity;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.List;
import org.tensorflow.lite.Interpreter;

public class FaceClassifier {
    private static final String MODEL_FILE = "MobileFaceNet.tflite";
    private static final int INPUT_SIZE = 112;
    private static final int OUTPUT_SIZE = 192;
    private int inputSize;
    private int[] inputShape;
    private org.tensorflow.lite.DataType inputDataType;
    private Interpreter interpreter;

    public FaceClassifier(Context context) throws IOException {
        try {
            interpreter = new Interpreter(loadModelFile(context, MODEL_FILE));
            
            // Inspect Input Tensor
            if (interpreter != null) {
                org.tensorflow.lite.Tensor inputTensor = interpreter.getInputTensor(0);
                inputShape = inputTensor.shape();
                inputDataType = inputTensor.dataType();
                inputSize = inputShape[1]; // Assuming [1, size, size, 3] usually
                
                android.util.Log.d("FaceClassifier", "Model Loaded: " + MODEL_FILE);
                android.util.Log.d("FaceClassifier", "Input Shape: " + java.util.Arrays.toString(inputShape));
                android.util.Log.d("FaceClassifier", "Input Type: " + inputDataType);
                android.util.Log.d("FaceClassifier", "Expected Bytes: " + inputTensor.numBytes());
            }
        } catch (Exception e) {
            e.printStackTrace();
            interpreter = null; 
        }
    }

    private MappedByteBuffer loadModelFile(Context context, String modelFile) throws IOException {
        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(modelFile);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    public float[] getEmbedding(Bitmap bitmap) {
        if (interpreter == null) return new float[OUTPUT_SIZE];

        // Resize to model input size
        Bitmap resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true);
        ByteBuffer input = convertBitmapToByteBuffer(resized);
        
        // Model outputs [2, 192] - two embeddings (likely for dual-input architecture)
        float[][] output = new float[2][OUTPUT_SIZE];
        interpreter.run(input, output);
        // Return the first embedding
        return output[0];
    }

    private ByteBuffer convertBitmapToByteBuffer(Bitmap bitmap) {
        // Get the actual expected buffer size from the model's input tensor
        int expectedBytes = interpreter.getInputTensor(0).numBytes();
        int numChannels = inputShape.length > 3 ? inputShape[3] : 3;
        
        int bytesPerChannel = (inputDataType == org.tensorflow.lite.DataType.FLOAT32) ? 4 : 1;
        
        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(expectedBytes);
        byteBuffer.order(ByteOrder.nativeOrder());
        int[] intValues = new int[inputSize * inputSize];
        bitmap.getPixels(intValues, 0, bitmap.getWidth(), 0, 0, bitmap.getWidth(), bitmap.getHeight());
        
        int pixel = 0;
        for (int i = 0; i < inputSize; ++i) {
            for (int j = 0; j < inputSize; ++j) {
                final int val = intValues[pixel++];
                // Normalization: (x - 128) / 128 gives range -1 to 1
                float r = (((val >> 16) & 0xFF) - 128.0f) / 128.0f;
                float g = (((val >> 8) & 0xFF) - 128.0f) / 128.0f;
                float b = ((val & 0xFF) - 128.0f) / 128.0f;

                if (bytesPerChannel == 4) {
                    byteBuffer.putFloat(r);
                    byteBuffer.putFloat(g);
                    byteBuffer.putFloat(b);
                    // If model expects more than 3 channels, add padding
                    for (int c = 3; c < numChannels; c++) {
                        byteBuffer.putFloat(0.0f);
                    }
                } else {
                    // Quantized: scale back to 0-255 range
                    byteBuffer.put((byte) ((r * 128.0f) + 128));
                    byteBuffer.put((byte) ((g * 128.0f) + 128));
                    byteBuffer.put((byte) ((b * 128.0f) + 128));
                    for (int c = 3; c < numChannels; c++) {
                        byteBuffer.put((byte) 128);
                    }
                }
            }
        }
        return byteBuffer;
    }

    public RecognizedFace recognize(float[] embedding, List<FaceEntity> registeredFaces) {
        RecognizedFace bestMatch = null;
        float minDistance = Float.MAX_VALUE;
        // Threshold for MobileFaceNet is usually around 0.8 - 1.0 for Euclidean distance
        float threshold = 1.0f; 

        for (FaceEntity face : registeredFaces) {
            float[] dbEmbedding = stringToFloatArray(face.embedding);
            float distance = euclideanDistance(embedding, dbEmbedding);
            if (distance < minDistance) {
                minDistance = distance;
                if (distance < threshold) {
                    bestMatch = new RecognizedFace(face.name, distance);
                }
            }
        }
        return bestMatch;
    }

    private float euclideanDistance(float[] e1, float[] e2) {
        float sum = 0.0f;
        for (int i = 0; i < e1.length; i++) {
            float diff = e1[i] - e2[i];
            sum += diff * diff;
        }
        return (float) Math.sqrt(sum);
    }

    public static String floatArrayToString(float[] array) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < array.length; i++) {
            sb.append(array[i]);
            if (i < array.length - 1) sb.append(",");
        }
        return sb.toString();
    }

    public static float[] stringToFloatArray(String str) {
        String[] parts = str.split(",");
        float[] array = new float[parts.length];
        for (int i = 0; i < parts.length; i++) {
            array[i] = Float.parseFloat(parts[i]);
        }
        return array;
    }

    public static class RecognizedFace {
        public String name;
        public float distance; // Confidence inverted
        public RecognizedFace(String name, float distance) {
            this.name = name;
            this.distance = distance;
        }
    }
}
