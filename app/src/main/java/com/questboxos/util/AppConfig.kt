package com.questboxos.util

/**
 * Central runtime configuration. Values are mutable to support quick calibration.
 * Keep this allocation-free during frame loops (read-only access).
 */
object AppConfig {
    // Rendering
    @Volatile var targetFps: Int = 72
    @Volatile var ipdMeters: Float = 0.062f
    @Volatile var lensDistortionK1: Float = 0.22f
    @Volatile var lensDistortionK2: Float = 0.10f
    @Volatile var chromaticAberration: Float = 0.003f
    @Volatile var eyeFovDegrees: Float = 90f
    @Volatile var renderScale: Float = 1.0f

    // Passthrough / environment
    @Volatile var passthroughEnabled: Boolean = true
    @Volatile var passthroughStereoOffset: Float = 0.015f

    // Hand tracking
    @Volatile var handTrackingEnabled: Boolean = true
    @Volatile var maxHands: Int = 2
    @Volatile var minHandDetectionConfidence: Float = 0.5f
    @Volatile var minHandPresenceConfidence: Float = 0.5f
    @Volatile var minTrackingConfidence: Float = 0.5f
    @Volatile var handOcclusionGraceMs: Long = 300L

    // Gestures
    @Volatile var pinchStartThreshold: Float = 0.028f   // meters in normalized hand space
    @Volatile var pinchEndThreshold: Float = 0.038f     // hysteresis
    @Volatile var fistCurlThreshold: Float = 0.62f
    @Volatile var palmMenuHoldMs: Long = 400L
    @Volatile var recenterHoldMs: Long = 2000L

    // Smoothing
    @Volatile var oneEuroMinCutoff: Float = 1.2f
    @Volatile var oneEuroBeta: Float = 0.018f
    @Volatile var oneEuroDerivateCutoff: Float = 1.0f

    // Debug
    @Volatile var showDebugOverlay: Boolean = true
}
