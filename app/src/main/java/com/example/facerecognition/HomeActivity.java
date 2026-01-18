package com.example.facerecognition;

import android.content.Intent;
import android.os.Bundle;
import android.widget.Button;
import androidx.appcompat.app.AppCompatActivity;

public class HomeActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_home);

        Button btnRegister = findViewById(R.id.btnGoToRegister);
        Button btnRecognize = findViewById(R.id.btnGoToRecognize);

        btnRegister.setOnClickListener(v -> {
            startActivity(new Intent(this, RegisterActivity.class));
        });

        btnRecognize.setOnClickListener(v -> {
            startActivity(new Intent(this, RecognitionActivity.class));
        });
        
        checkModels();
    }
    
    private void checkModels() {
        try {
            String[] assets = getAssets().list("");
            boolean hasFaceNet = false;
            boolean hasAntiSpoof = false;
            if (assets != null) {
                for (String file : assets) {
                    if (file.equals("MobileFaceNet.tflite")) hasFaceNet = true;
                    if (file.equals("FaceAntiSpoofing.tflite")) hasAntiSpoof = true;
                }
            }
            
            if (!hasFaceNet || !hasAntiSpoof) {
                new androidx.appcompat.app.AlertDialog.Builder(this)
                    .setTitle("Missing Models")
                    .setMessage("You must download 'MobileFaceNet.tflite' and 'FaceAntiSpoofing.tflite' and put them in assets folder.\n\nWithout them, the app will NOT work safely.")
                    .setPositiveButton("OK", null)
                    .show();
            }
        } catch (java.io.IOException e) {
            e.printStackTrace();
        }
    }
}
