package com.questboxos.tracking

/**
 * JNI bridge to the native hybrid hand-tracking core (One-Euro + Kalman + gesture logic).
 * All methods are thread-safe on the native side (mutex guarded).
 */
object NativeBridge {
    init {
        System.loadLibrary("questboxos_native")
    }

    external fun nativeInit(
        minCutoff: Float,
        beta: Float,
        dCutoff: Float,
        pinchStart: Float,
        pinchEnd: Float,
        fistCurlThreshold: Float,
        palmMenuHoldMs: Float,
        recenterHoldMs: Float,
        occlusionGraceMs: Float
    )

    external fun nativeReset()

    /**
     * Feed raw MediaPipe landmarks (21 * 3 floats: x,y,z) for one hand.
     * timestampMs should be the frame timestamp in milliseconds (monotonic).
     */
    external fun nativeOnLandmarks(
        handIndex: Int,
        isRight: Boolean,
        confidence: Float,
        landmarks: FloatArray,
        timestampMs: Long
    )

    /** Advance prediction for all hands to nowMs (call from render loop). */
    external fun nativePredict(nowMs: Long)

    /**
     * Get packed hand state for rendering/interaction.
     * Returns null if unavailable.
     *
     * Layout (84 floats):
     * [0]=tracked [1]=isRight [2]=confidence [3]=pinchStrength [4]=gestureBits [5]=ageMs
     * [6..8]=palmCenter [9..11]=palmNormal [12..14]=rayOrigin [15..17]=rayDir [18..20]=velocity
     * [21..83]=worldLandmarks (21*3)
     */
    external fun nativeGetHand(handIndex: Int, nowMs: Long): FloatArray?
}
