package com.questboxos.tracking

/**
 * Kotlin-side snapshot of a hand. Populated from NativeBridge packed array.
 * Mutable and reused to avoid allocations in the render loop.
 */
class HandState {
    var tracked: Boolean = false
    var isRight: Boolean = true
    var confidence: Float = 0f
    var pinchStrength: Float = 0f
    var gestureBits: Int = 0
    var ageMs: Float = 9999f

    val palmCenter = FloatArray(3)
    val palmNormal = FloatArray(3)
    val rayOrigin = FloatArray(3)
    val rayDir = FloatArray(3)
    val velocity = FloatArray(3)
    val landmarks = FloatArray(21 * 3) // world/predicted landmarks

    fun updateFromPacked(packed: FloatArray?) {
        if (packed == null || packed.size < 84) {
            tracked = false
            gestureBits = 0
            pinchStrength = 0f
            ageMs = 9999f
            return
        }
        tracked = packed[0] > 0.5f
        isRight = packed[1] > 0.5f
        confidence = packed[2]
        pinchStrength = packed[3]
        gestureBits = packed[4].toInt()
        ageMs = packed[5]
        palmCenter[0] = packed[6]; palmCenter[1] = packed[7]; palmCenter[2] = packed[8]
        palmNormal[0] = packed[9]; palmNormal[1] = packed[10]; palmNormal[2] = packed[11]
        rayOrigin[0] = packed[12]; rayOrigin[1] = packed[13]; rayOrigin[2] = packed[14]
        rayDir[0] = packed[15]; rayDir[1] = packed[16]; rayDir[2] = packed[17]
        velocity[0] = packed[18]; velocity[1] = packed[19]; velocity[2] = packed[20]
        System.arraycopy(packed, 21, landmarks, 0, 63)
    }

    fun hasGesture(bit: Int): Boolean = (gestureBits and bit) != 0
}

object GestureBits {
    const val NONE = 0
    const val PINCH = 1 shl 0
    const val PINCH_DOWN = 1 shl 1
    const val PINCH_UP = 1 shl 2
    const val DRAG = 1 shl 3
    const val PALM_MENU = 1 shl 4
    const val FIST = 1 shl 5
    const val FIST_SCROLL = 1 shl 6
    const val RECENTER_HOLD = 1 shl 7
}
