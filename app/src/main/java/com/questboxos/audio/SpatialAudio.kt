package com.questboxos.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Lightweight audio/haptics feedback. Uses SoundPool for low-latency click sounds.
 * The click sound is synthesized at startup into a small PCM buffer (no asset dependency).
 */
class SpatialAudio(context: Context) {
    private val soundPool: SoundPool = SoundPool.Builder()
        .setMaxStreams(4)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
        )
        .build()

    private val vibrator: Vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
        vm.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
    }

    private var clickSoundId: Int = 0

    init {
        // Generate a short click tone at runtime to avoid bundling binary assets.
        clickSoundId = generateClickSound()
    }

    private fun generateClickSound(): Int {
        // Synthesize a 20ms 1kHz decaying click into a WAV in cache dir and load it.
        val sampleRate = 22050
        val samples = (sampleRate * 0.02f).toInt()
        val pcm = ByteArray(samples * 2)
        var phase = 0.0
        val freq = 1000.0
        for (i in 0 until samples) {
            val env = 1.0 - (i.toDouble() / samples)
            val v = (kotlin.math.sin(phase) * env * Short.MAX_VALUE * 0.6).toInt().toShort()
            pcm[i * 2] = (v.toInt() and 0xFF).toByte()
            pcm[i * 2 + 1] = ((v.toInt() shr 8) and 0xFF).toByte()
            phase += 2.0 * Math.PI * freq / sampleRate
        }
        val wav = buildWav(pcm, sampleRate)
        val file = java.io.File.createTempFile("click", ".wav")
        file.writeBytes(wav)
        val id = soundPool.load(file.absolutePath, 1)
        file.delete()
        return id
    }

    private fun buildWav(pcm: ByteArray, sampleRate: Int): ByteArray {
        val total = 44 + pcm.size
        val out = java.nio.ByteBuffer.allocate(total).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        out.put("RIFF".toByteArray())
        out.putInt(total - 8)
        out.put("WAVE".toByteArray())
        out.put("fmt ".toByteArray())
        out.putInt(16) // PCM chunk size
        out.putShort(1) // PCM format
        out.putShort(1) // mono
        out.putInt(sampleRate)
        out.putInt(sampleRate * 2)
        out.putShort(2) // block align
        out.putShort(16) // bits per sample
        out.put("data".toByteArray())
        out.putInt(pcm.size)
        out.put(pcm)
        return out.array()
    }

    fun playClick(volume: Float = 0.7f) {
        if (clickSoundId != 0) {
            soundPool.play(clickSoundId, volume, volume, 1, 0, 1f)
        }
        hapticTick()
    }

    fun playHover(volume: Float = 0.25f) {
        if (clickSoundId != 0) {
            soundPool.play(clickSoundId, volume, volume, 1, 0, 1.6f)
        }
    }

    fun hapticTick() {
        if (!vibrator.hasVibrator()) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(12)
        }
    }

    fun release() {
        soundPool.release()
    }
}
