package com.questboxos.ui

import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.Window
import android.widget.FrameLayout
import android.widget.TextView
import android.graphics.Color

/**
 * Minimal on-screen HUD overlay for debug/status when not wearing the headset.
 * Kept very lightweight; can be hidden in production.
 */
class VrHud(private val activity: android.app.Activity) {
    private val handler = Handler(Looper.getMainLooper())
    private var textView: TextView? = null

    fun attachToWindow(window: Window) {
        val tv = TextView(activity).apply {
            text = "QuestBox OS"
            setTextColor(Color.parseColor("#AAE8F7"))
            textSize = 10f
            setPadding(16, 8, 16, 8)
            setBackgroundColor(Color.parseColor("#33000000"))
        }
        textView = tv
        val decor = window.decorView as? FrameLayout ?: return
        val lp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.CENTER_HORIZONTAL
        )
        decor.addView(tv, lp)
    }

    fun updateFps(fps: Int) {
        val tv = textView ?: return
        val current = tv.tag as? String ?: ""
        tv.tag = current
        // FPS is shown in panel; HUD shows minimal info.
        tv.text = "QuestBox OS • $fps FPS"
    }

    fun updateStatus(status: String) {
        val tv = textView ?: return
        val fpsText = tv.text.toString().substringBefore(" • Hands")
        tv.text = "$fpsText • Hands $status"
    }

    fun onResume() { textView?.visibility = View.VISIBLE }
    fun onPause() { /* no-op */ }
}
