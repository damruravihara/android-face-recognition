package com.example.facerecognition;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import com.google.mlkit.vision.face.Face;

public class FaceBoxGraphic extends GraphicOverlay.Graphic {
    private static final float BOX_STROKE_WIDTH = 5.0f;
    private static final float TEXT_SIZE = 50.0f;

    private final Paint boxPaint;
    private final Paint textPaint;
    private final Face face;
    private final String name;
    private final boolean isReal;
    private final float livenessScore;

    public FaceBoxGraphic(GraphicOverlay overlay, Face face, String name, boolean isReal, float livenessScore) {
        super(overlay);
        this.face = face;
        this.name = name;
        this.isReal = isReal;
        this.livenessScore = livenessScore;

        boxPaint = new Paint();
        boxPaint.setColor(isReal ? Color.GREEN : Color.RED);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(BOX_STROKE_WIDTH);

        textPaint = new Paint();
        textPaint.setColor(isReal ? Color.GREEN : Color.RED);
        textPaint.setTextSize(TEXT_SIZE);
    }

    @Override
    public void draw(Canvas canvas) {
        Rect boundingBox = face.getBoundingBox();

        // Adjust for scaling
        float left = translateX(boundingBox.left);
        float top = translateY(boundingBox.top);
        float right = translateX(boundingBox.right);
        float bottom = translateY(boundingBox.bottom);

        RectF rect = new RectF(left, top, right, bottom);
        canvas.drawRect(rect, boxPaint);

        String text = (name != null ? name : "Unknown") + String.format(" (%.2f)", livenessScore);
        canvas.drawText(text, left, top - 10, textPaint);
        
        if (!isReal) {
             canvas.drawText("SPOOF!", left, bottom + TEXT_SIZE, textPaint);
        }
    }
}
