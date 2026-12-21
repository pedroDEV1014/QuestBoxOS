package com.questboxos.tracking

import android.os.SystemClock
import com.questboxos.util.AppConfig
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Thread-safe bridge between the hand-tracking (camera/ML thread + native) and the GL render thread.
 * The render thread polls snapshots; the ML thread pushes landmark updates.
 *
 * This class also computes edge-triggered gestures (pinch down/up) with hysteresis-aware state
 * that complements the native detector.
 */
class GestureBridge {

    // Reusable packed snapshots for two hands (written by render thread only).
    val leftHand = HandState()
    val rightHand = HandState()

    // Edge detection state (render thread only).
    private var prevPinchLeft = false
    private var prevPinchRight = false
    private var prevPalmMenuLeft = false
    private var prevPalmMenuRight = false
    private var prevRecenterHold = false
    private var lastFistScrollYLeft = 0f
    private var lastFistScrollYRight = 0f
    private var lastScrollTimeMs = 0L

    // Events consumed by renderer/UI.
    val pinchDownEvent = AtomicBoolean(false)
    val pinchUpEvent = AtomicBoolean(false)
    val palmMenuToggleEvent = AtomicBoolean(false)
    val recenterEvent = AtomicBoolean(false)
    val scrollDelta = AtomicLong(java.lang.Float.floatToRawIntBits(0f).toLong())

    /** Called by render thread once per frame to refresh hand states from native. */
    fun pollNative() {
        val now = SystemClock.uptimeMillis()
        NativeBridge.nativePredict(now)
        leftHand.updateFromPacked(NativeBridge.nativeGetHand(0, now))
        rightHand.updateFromPacked(NativeBridge.nativeGetHand(1, now))
        detectEdges(now)
    }

    private fun detectEdges(now: Long) {
        val pinchLeft = leftHand.tracked && leftHand.hasGesture(GestureBits.PINCH)
        val pinchRight = rightHand.tracked && rightHand.hasGesture(GestureBits.PINCH)

        if ((pinchLeft && !prevPinchLeft) || (pinchRight && !prevPinchRight)) {
            pinchDownEvent.set(true)
        }
        if ((!pinchLeft && prevPinchLeft) || (!pinchRight && prevPinchRight)) {
            pinchUpEvent.set(true)
        }
        prevPinchLeft = pinchLeft
        prevPinchRight = pinchRight

        val palmLeft = leftHand.tracked && leftHand.hasGesture(GestureBits.PALM_MENU)
        val palmRight = rightHand.tracked && rightHand.hasGesture(GestureBits.PALM_MENU)
        if ((palmLeft && !prevPalmMenuLeft) || (palmRight && !prevPalmMenuRight)) {
            palmMenuToggleEvent.set(true)
        }
        prevPalmMenuLeft = palmLeft
        prevPalmMenuRight = palmRight

        val recenter = (leftHand.tracked && leftHand.hasGesture(GestureBits.RECENTER_HOLD)) ||
            (rightHand.tracked && rightHand.hasGesture(GestureBits.RECENTER_HOLD))
        if (recenter && !prevRecenterHold) {
            recenterEvent.set(true)
        }
        prevRecenterHold = recenter

        // Scroll: integrate vertical velocity from a fisted hand.
        var scroll = 0f
        val dt = ((now - lastScrollTimeMs).coerceAtLeast(1)).toFloat() / 1000f
        if (leftHand.tracked && leftHand.hasGesture(GestureBits.FIST_SCROLL)) {
            scroll += -leftHand.velocity[1] * dt * 1.8f
        }
        if (rightHand.tracked && rightHand.hasGesture(GestureBits.FIST_SCROLL)) {
            scroll += -rightHand.velocity[1] * dt * 1.8f
        }
        if (kotlin.math.abs(scroll) > 0.0005f) {
            scrollDelta.set(java.lang.Float.floatToRawIntBits(scroll).toLong())
        }
        lastScrollTimeMs = now
    }

    fun consumePinchDown(): Boolean = pinchDownEvent.getAndSet(false)
    fun consumePinchUp(): Boolean = pinchUpEvent.getAndSet(false)
    fun consumePalmMenuToggle(): Boolean = palmMenuToggleEvent.getAndSet(false)
    fun consumeRecenter(): Boolean = recenterEvent.getAndSet(false)

    fun consumeScrollDelta(): Float {
        val bits = scrollDelta.getAndSet(java.lang.Float.floatToRawIntBits(0f).toLong())
        return java.lang.Float.intBitsToFloat(bits.toInt())
    }

    /** The currently active hand for pointing (prefers pinching/tracked right hand). */
    fun activeHand(): HandState? {
        return when {
            rightHand.tracked && (rightHand.hasGesture(GestureBits.PINCH) || rightHand.pinchStrength > 0.2f) -> rightHand
            leftHand.tracked && (leftHand.hasGesture(GestureBits.PINCH) || leftHand.pinchStrength > 0.2f) -> leftHand
            rightHand.tracked -> rightHand
            leftHand.tracked -> leftHand
            else -> null
        }
    }
}
