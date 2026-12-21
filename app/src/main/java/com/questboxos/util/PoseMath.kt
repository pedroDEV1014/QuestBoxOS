package com.questboxos.util

import android.opengl.Matrix
import kotlin.math.sqrt

/** Small math helpers. Avoid allocations in hot paths by using output arrays. */
object PoseMath {
    fun quatToMatrix(q: FloatArray, outMat: FloatArray) {
        // q = [x,y,z,w]
        val x = q[0]; val y = q[1]; val z = q[2]; val w = q[3]
        val xx = x * x; val yy = y * y; val zz = z * z
        val xy = x * y; val xz = x * z; val yz = y * z
        val wx = w * x; val wy = w * y; val wz = w * z

        outMat[0] = 1f - 2f * (yy + zz)
        outMat[1] = 2f * (xy + wz)
        outMat[2] = 2f * (xz - wy)
        outMat[3] = 0f

        outMat[4] = 2f * (xy - wz)
        outMat[5] = 1f - 2f * (xx + zz)
        outMat[6] = 2f * (yz + wx)
        outMat[7] = 0f

        outMat[8] = 2f * (xz + wy)
        outMat[9] = 2f * (yz - wx)
        outMat[10] = 1f - 2f * (xx + yy)
        outMat[11] = 0f

        outMat[12] = 0f; outMat[13] = 0f; outMat[14] = 0f; outMat[15] = 1f
    }

    fun normalizeQuat(q: FloatArray) {
        val n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]).coerceAtLeast(1e-6f)
        q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n
    }

    fun invertRotation(src: FloatArray, out: FloatArray) {
        // Rotation matrix inverse is transpose
        Matrix.transposeM(out, 0, src, 0)
    }

    fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

    fun clamp(v: Float, min: Float, max: Float): Float = when {
        v < min -> min
        v > max -> max
        else -> v
    }
}
