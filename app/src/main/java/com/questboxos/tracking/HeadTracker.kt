package com.questboxos.tracking

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.Matrix
import android.os.SystemClock
import com.questboxos.util.PoseMath
import kotlin.math.abs

/**
 * 3DoF head tracking using TYPE_ROTATION_VECTOR (fused gyro+accel+mag).
 * Applies low-latency smoothing and supports recentering.
 *
 * Outputs a head rotation matrix (world-from-head) suitable for view matrix inversion.
 */
class HeadTracker(context: Context) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotationSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

    // Latest sensor quaternion [x,y,z,w]
    private val sensorQuat = floatArrayOf(0f, 0f, 0f, 1f)
    private val smoothedQuat = floatArrayOf(0f, 0f, 0f, 1f)
    private val hasSmoothed = booleanArrayOf(false)

    // Matrices
    private val rotationMatrix = FloatArray(16)
    private val recenterMatrix = FloatArray(16)
    private val recenterInverse = FloatArray(16)
    private val tempMatrix = FloatArray(16)
    private val outputMatrix = FloatArray(16)

    @Volatile private var lastSensorTimestampNs: Long = 0L
    @Volatile private var lastUpdateMs: Long = 0L

    // Simple predictive smoothing: blend toward sensor with adaptive factor.
    private var lastDeltaAngle = 0f

    init {
        Matrix.setIdentityM(rotationMatrix, 0)
        Matrix.setIdentityM(recenterMatrix, 0)
        Matrix.setIdentityM(recenterInverse, 0)
        Matrix.setIdentityM(outputMatrix, 0)
    }

    fun start() {
        rotationSensor?.let {
            // SENSOR_DELAY_FASTEST for lowest latency; sensor fusion runs in sensor hub.
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    fun recenter() {
        synchronized(this) {
            // Capture current yaw/pitch/roll as the new forward.
            System.arraycopy(rotationMatrix, 0, recenterMatrix, 0, 16)
            PoseMath.invertRotation(recenterMatrix, recenterInverse)
        }
    }

    /**
     * Returns the current head orientation matrix (head-to-world rotation) into outMat (16 floats).
     * Call from render thread.
     */
    fun getHeadMatrix(outMat: FloatArray) {
        synchronized(this) {
            // output = recenterInverse * rotationMatrix
            Matrix.multiplyMM(tempMatrix, 0, recenterInverse, 0, rotationMatrix, 0)
            System.arraycopy(tempMatrix, 0, outMat, 0, 16)
        }
    }

    fun getLastUpdateAgeMs(): Long = SystemClock.uptimeMillis() - lastUpdateMs

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR &&
            event.sensor.type != Sensor.TYPE_GAME_ROTATION_VECTOR) return

        val q = FloatArray(4)
        SensorManager.getQuaternionFromVector(q, event.values)
        // SensorManager gives [w,x,y,z], convert to [x,y,z,w]
        sensorQuat[0] = q[1]
        sensorQuat[1] = q[2]
        sensorQuat[2] = q[3]
        sensorQuat[3] = q[0]
        PoseMath.normalizeQuat(sensorQuat)

        val nowNs = event.timestamp
        val dt = if (lastSensorTimestampNs == 0L) 0.016f
                 else ((nowNs - lastSensorTimestampNs).coerceAtLeast(1_000_000L) / 1_000_000_000f)
        lastSensorTimestampNs = nowNs

        synchronized(this) {
            if (!hasSmoothed[0]) {
                System.arraycopy(sensorQuat, 0, smoothedQuat, 0, 4)
                hasSmoothed[0] = true
            } else {
                // Adaptive slerp-like lerp: faster when moving quickly, smoother when still.
                val dot = abs(smoothedQuat[0]*sensorQuat[0] + smoothedQuat[1]*sensorQuat[1] +
                        smoothedQuat[2]*sensorQuat[2] + smoothedQuat[3]*sensorQuat[3]).coerceIn(0f, 1f)
                val angle = (2f * kotlin.math.acos(dot)) // radians
                val angularSpeed = angle / dt.coerceAtLeast(0.001f)
                lastDeltaAngle = angle

                // Blend factor: 0.15 when still, up to 0.85 when fast.
                val t = (0.15f + (angularSpeed * 0.08f)).coerceIn(0.15f, 0.85f)
                nlerp(smoothedQuat, sensorQuat, t, smoothedQuat)
                PoseMath.normalizeQuat(smoothedQuat)
            }

            PoseMath.quatToMatrix(smoothedQuat, rotationMatrix)
            // Sensor rotation vector is in a coordinate system that needs remap for landscape VR.
            // Remap so that: X = right, Y = up, Z = out of screen (toward user) when phone is landscape.
            val remapped = SensorManager.remapCoordinateSystem(
                rotationMatrix,
                SensorManager.AXIS_X,
                SensorManager.AXIS_Z,
                tempMatrix
            )
            if (remapped) {
                System.arraycopy(tempMatrix, 0, rotationMatrix, 0, 16)
            }
            lastUpdateMs = SystemClock.uptimeMillis()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        // Could surface calibration status to HUD.
    }

    private fun nlerp(a: FloatArray, b: FloatArray, t: Float, out: FloatArray) {
        // Ensure shortest path.
        var dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
        val sign = if (dot < 0f) -1f else 1f
        out[0] = a[0] + (b[0] * sign - a[0]) * t
        out[1] = a[1] + (b[1] * sign - a[1]) * t
        out[2] = a[2] + (b[2] * sign - a[2]) * t
        out[3] = a[3] + (b[3] * sign - a[3]) * t
    }
}
