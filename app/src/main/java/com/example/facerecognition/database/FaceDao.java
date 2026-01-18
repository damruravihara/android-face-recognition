package com.example.facerecognition.database;

import androidx.room.Dao;
import androidx.room.Insert;
import androidx.room.Query;
import java.util.List;

@Dao
public interface FaceDao {
    @Query("SELECT * FROM faces")
    List<FaceEntity> getAll();

    @Insert
    void insert(FaceEntity face);
    
    @Query("DELETE FROM faces")
    void deleteAll();
}
