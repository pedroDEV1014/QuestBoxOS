package com.questboxos.tracking

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.questboxos.util.AppConfig
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Owns CameraX + MediaPipe HandLandmarker (LIVE_STREAM, GPU delegate).
 * Runs analysis on a dedicated background thread and feeds landmarks into NativeBridge.
 * Also exposes the latest camera frame as a bitmap/texture source for passthrough.
 */
class HandTrackingManager(
    private val context: Context,
    private val gestureBridge: GestureBridge
) {
    companion object {
        private const val TAG = "HandTrackingManager"
        private const val MODEL_ASSET = "hand_landmarker.task"
    }

    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "qbx-hand-ml").apply {
            priority = Thread.MAX_PRIORITY
            isDaemon = true
        }
    }
    private var cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "qbx-camera").apply {
            priority = Thread.NORM_PRIORITY + 1
            isDaemon = true
        }
    }

    @Volatile private var handLandmarker: HandLandmarker? = null
    @Volatile private var cameraProvider: ProcessCameraProvider? = null
    private val running = AtomicBoolean(false)

    // Reusable buffers to avoid allocations in the analysis loop.
    private val landmarkBuffer = FloatArray(21 * 3)
    private val rotateMatrix = Matrix()

    val cameraFrameProvider = CameraFrameProvider()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        NativeBridge.nativeInit(
            AppConfig.oneEuroMinCutoff,
            AppConfig.oneEuroBeta,
            AppConfig.oneEuroDerivateCutoff,
            AppConfig.pinchStartThreshold,
            AppConfig.pinchEndThreshold,
            AppConfig.fistCurlThreshold,
            AppConfig.palmMenuHoldMs.toFloat(),
            AppConfig.recenterHoldMs.toFloat(),
            AppConfig.handOcclusionGraceMs.toFloat()
        )
        setupHandLandmarker()
        bindCamera()
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        try {
            cameraProvider?.unbindAll()
        } catch (_: Exception) {}
        try {
            handLandmarker?.close()
        } catch (_: Exception) {}
        handLandmarker = null
        analysisExecutor.shutdown()
        cameraExecutor.shutdown()
    }

    private fun setupHandLandmarker() {
        try {
            val baseOptionsBuilder = BaseOptions.builder()
                .setModelAssetPath(MODEL_ASSET)
            // Try GPU delegate first for lower latency.
            val baseOptions = try {
                baseOptionsBuilder.setDelegate(Delegate.GPU).build()
            } catch (e: Exception) {
                Log.w(TAG, "GPU delegate unavailable, falling back to CPU", e)
                baseOptionsBuilder.setDelegate(Delegate.CPU).build()
            }

            val options = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumHands(AppConfig.maxHands)
                .setMinHandDetectionConfidence(AppConfig.minHandDetectionConfidence)
                .setMinHandPresenceConfidence(AppConfig.minHandPresenceConfidence)
                .setMinTrackingConfidence(AppConfig.minTrackingConfidence)
                .setResultListener(::onHandResult)
                .setErrorListener { e -> Log.e(TAG, "HandLandmarker error", e) }
                .build()

            handLandmarker = HandLandmarker.createFromOptions(context, options)
            Log.i(TAG, "HandLandmarker initialized")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize HandLandmarker. Make sure $MODEL_ASSET is in assets/", e)
        }
    }

    private fun bindCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                bindCameraUseCases(provider)
            } catch (e: Exception) {
                Log.e(TAG, "Camera provider failed", e)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun bindCameraUseCases(provider: ProcessCameraProvider) {
        val lifecycleOwner = context as? LifecycleOwner ?: run {
            Log.e(TAG, "Context is not a LifecycleOwner; cannot bind CameraX")
            return
        }

        val resolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                // Low-ish resolution for ML to keep FPS high; passthrough scales up.
                ResolutionStrategy(
                    android.util.Size(640, 480),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                )
            )
            .build()

        val imageAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
            if (!running.get()) {
                imageProxy.close()
                return@setAnalyzer
            }
            try {
                // Reuse a bitmap buffer to reduce allocations in the analysis loop.
                val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
                bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

                // Rotate to upright for MediaPipe; also mirror if desired later.
                val rotation = imageProxy.imageInfo.rotationDegrees
                val rotated = if (rotation != 0) {
                    rotateMatrix.reset()
                    rotateMatrix.postRotate(rotation.toFloat())
                    Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, rotateMatrix, true)
                } else bitmap

                // Publish frame for passthrough rendering (GL thread will consume).
                cameraFrameProvider.updateFrame(rotated)

                val mpImage: MPImage = BitmapImageBuilder(rotated).build()
                val frameTime = SystemClock.uptimeMillis()
                handLandmarker?.detectAsync(mpImage, frameTime)

                // Do not recycle bitmaps here: the GL thread may be uploading the latest frame.
                // (Prototype tradeoff; production should use a SurfaceTexture/ImageReader pipeline.)
            } catch (e: Exception) {
                Log.e(TAG, "Frame analysis error", e)
            } finally {
                imageProxy.close()
            }
        }

        val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

        try {
            provider.unbindAll()
            provider.bindToLifecycle(lifecycleOwner, cameraSelector, imageAnalysis)
            Log.i(TAG, "CameraX bound (back camera, 640x480 target)")
        } catch (e: Exception) {
            Log.e(TAG, "bindCameraUseCases failed", e)
        }
    }

    private fun onHandResult(result: HandLandmarkerResult, input: MPImage) {
        if (!running.get()) return
        try {
            val timestampMs = SystemClock.uptimeMillis()
            val hands = result.landmarks()
            val handedness = result.handedness()

            // Mark up to 2 hands; if fewer, we just don't update the missing slot (native will age it out).
            val count = minOf(hands.size, AppConfig.maxHands, 2)
            for (i in 0 until count) {
                val lmList = hands[i]
                if (lmList.size < 21) continue
                for (j in 0 until 21) {
                    val lm = lmList[j]
                    landmarkBuffer[j * 3 + 0] = lm.x()
                    landmarkBuffer[j * 3 + 1] = lm.y()
                    landmarkBuffer[j * 3 + 2] = lm.z()
                }
                // MediaPipe handedness is mirrored relative to image; treat "Right" as right hand.
                val isRight = if (i < handedness.size && handedness[i].isNotEmpty()) {
                    handedness[i][0].categoryName().equals("Right", ignoreCase = true)
                } else {
                    i == 1
                }
                val confidence = if (i < handedness.size && handedness[i].isNotEmpty()) {
                    handedness[i][0].score()
                } else 0.7f

                NativeBridge.nativeOnLandmarks(i, isRight, confidence, landmarkBuffer, timestampMs)
            }
        } catch (e: Exception) {
            Log.e(TAG, "onHandResult error", e)
        }
    }
}

/**
 * Thread-safe latest-frame holder. The GL thread polls and uploads to a texture.
 * Uses a simple double-reference swap to avoid blocking the camera thread.
 *
 * Note: we intentionally do NOT recycle bitmaps here to avoid a race where the GL thread
 * is uploading a frame while the camera thread replaces it. The GC will reclaim them;
 * for production, replace with an EGL Image / SurfaceTexture / ImageReader-based pipeline.
 */
class CameraFrameProvider {
    @Volatile private var latestFrame: Bitmap? = null
    @Volatile private var frameVersion: Long = 0L
    private var consumedVersion: Long = -1L

    fun updateFrame(bitmap: Bitmap) {
        latestFrame = bitmap
        frameVersion++
    }

    /**
     * Returns the latest frame if it hasn't been consumed yet, else null.
     * Caller (GL thread) must NOT recycle the returned bitmap.
     */
    fun consumeIfNew(): Bitmap? {
        val v = frameVersion
        if (v == consumedVersion) return null
        val frame = latestFrame ?: return null
        if (frame.isRecycled) return null
        consumedVersion = v
        return frame
    }

    fun hasFrame(): Boolean = latestFrame != null
}
