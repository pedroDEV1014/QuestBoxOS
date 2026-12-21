# QuestBox OS - keep JNI/native bridge and MediaPipe classes
-keep class com.questboxos.** { *; }
-keep class com.google.mediapipe.** { *; }
-keep class com.google.protobuf.** { *; }
-dontwarn com.google.mediapipe.**
-dontwarn org.tensorflow.**
-dontwarn com.google.auto.value.**
