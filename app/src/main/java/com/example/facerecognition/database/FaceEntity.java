package com.example.facerecognition.database;

import androidx.room.ColumnInfo;
import androidx.room.Entity;
import androidx.room.PrimaryKey;

@Entity(tableName = "faces")
public class FaceEntity {
    @PrimaryKey(autoGenerate = true)
    public int uid;

    @ColumnInfo(name = "name")
    public String name;

    @ColumnInfo(name = "embedding")
    public String embedding; // Stored as comma-separated values

    @ColumnInfo(name = "image_base64")
    public String imageBase64;

    public FaceEntity(String name, String embedding, String imageBase64) {
        this.name = name;
        this.embedding = embedding;
        this.imageBase64 = imageBase64;
    }
}
