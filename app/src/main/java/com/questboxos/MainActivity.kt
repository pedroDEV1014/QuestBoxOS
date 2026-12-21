package com.questboxos

import android.Manifest
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.questboxos.audio.SpatialAudio
import com.questboxos.tracking.HandTrackingManager
import com.questboxos.tracking.HeadTracker
import com.questboxos.ui.VrHud
import com.questboxos.util.AppConfig
import com.questboxos.vr.VrRenderer

class MainActivity : ComponentActivity() {

    private lateinit var glView: GLSurfaceView
    private lateinit var renderer: VrRenderer
    private lateinit var headTracker: HeadTracker
    private lateinit var handTrackingManager: HandTrackingManager
    private lateinit var spatialAudio: SpatialAudio
    private lateinit var hud: VrHud

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startHandTracking() else {
            // App still runs in virtual-only mode without passthrough/hands.
            AppConfig.passthroughEnabled = false
            AppConfig.handTrackingEnabled = false
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // Lock brightness to a comfortable VR level (can be made configurable).
        window.attributes = window.attributes.apply { screenBrightness = 0.85f }
        setImmersiveMode()

        spatialAudio = SpatialAudio(this)
        headTracker = HeadTracker(this)
        renderer = VrRenderer(this, headTracker, spatialAudio)
        handTrackingManager = HandTrackingManager(this, renderer.gestureBridge)
        hud = VrHud(this)

        glView = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            preserveEGLContextOnPause = true
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
            // Touch fallback for calibration in non-VR debugging.
            setOnTouchListener { _, event ->
                renderer.onTouchFallback(event)
                true
            }
        }

        setContentView(glView)
        hud.attachToWindow(window)

        renderer.onFpsUpdate = { fps ->
            runOnUiThread { hud.updateFps(fps) }
        }
        renderer.onStatusUpdate = { status ->
            runOnUiThread { hud.updateStatus(status) }
        }

        ensureCameraPermissionAndStart()
    }

    private fun ensureCameraPermissionAndStart() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) startHandTracking() else cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun startHandTracking() {
        if (!AppConfig.handTrackingEnabled) return
        handTrackingManager.start()
        renderer.bindCameraSource(handTrackingManager.cameraFrameProvider)
    }

    override fun onResume() {
        super.onResume()
        setImmersiveMode()
        headTracker.start()
        glView.onResume()
        hud.onResume()
    }

    override fun onPause() {
        hud.onPause()
        glView.onPause()
        headTracker.stop()
        super.onPause()
    }

    override fun onDestroy() {
        handTrackingManager.stop()
        spatialAudio.release()
        super.onDestroy()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) setImmersiveMode()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        // Quick recenter via volume buttons for VR Box usage.
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            headTracker.recenter()
            spatialAudio.playClick()
            renderer.requestRecenter()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    private fun setImmersiveMode() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility = (
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_FULLSCREEN
            )
    }
}
