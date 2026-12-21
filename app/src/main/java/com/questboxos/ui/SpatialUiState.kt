package com.questboxos.ui

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Renders the spatial dashboard panel into a Bitmap that is uploaded as a GL texture.
 * Also owns UI hit-testing and state (buttons, scroll, palm menu).
 *
 * This keeps UI logic simple and allocation-light (reuses Paint/Bitmap/Canvas).
 */
class SpatialUiState {

    enum class Action { NONE, RECENTER, TOGGLE_PASSTHROUGH, RECALIBRATE, TOGGLE_HAND_STYLE }

    @Volatile var questHands: Boolean = true

    // Live status
    @Volatile var fps: Int = 0
    @Volatile var handStatus: String = "L:-- R:--"
    @Volatile var passthrough: Boolean = true
    @Volatile var palmMenuOpen: Boolean = false
    @Volatile var lastAction: Action = Action.NONE

    // Scroll state for a simple content list
    private var scrollOffset: Float = 0f

    // Button rects in normalized panel UV space (0..1)
    data class UiButton(val id: Action, val rect: RectF, val label: String)
    private val buttons = listOf(
        UiButton(Action.RECENTER, RectF(0.06f, 0.72f, 0.30f, 0.86f), "Recenter"),
        UiButton(Action.TOGGLE_PASSTHROUGH, RectF(0.36f, 0.72f, 0.64f, 0.86f), "Passthrough"),
        UiButton(Action.RECALIBRATE, RectF(0.70f, 0.72f, 0.82f, 0.86f), "Calibrar"),
        UiButton(Action.TOGGLE_HAND_STYLE, RectF(0.84f, 0.72f, 0.96f, 0.86f), "Mãos")
    )

    // Paints reused
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val panelPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#B0D7E6")
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
    }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4FE3FF")
    }
    private val buttonPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#1A2A36")
        style = Paint.Style.FILL
    }
    private val buttonStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4FE3FF")
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val chipPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#223444")
    }
    // Additional reusable paints (avoid per-refresh allocations).
    private val contentPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val fontPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val overlayPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val overlayStroke = Paint(Paint.ANTI_ALIAS_FLAG)
    private val chipRect = RectF()
    private val buttonRect = RectF()
    private val panelRect = RectF()
    private val lines = listOf(
        "• Browser 3D (WebView em textura) — base pronta para integração.",
        "• Pinch para clicar botões. Mão fechada + mover = scroll.",
        "• Palma voltada para o rosto abre/fecha menu rápido.",
        "• Segurar punho fechado por 2s recentraliza o ambiente.",
        "• Use volume +/- como recenter físico (VR Box)."
    )

    fun renderPanelBitmap(width: Int, height: Int): Bitmap {
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        renderPanelInto(bmp)
        return bmp
    }

    fun renderPanelInto(bmp: Bitmap) {
        val canvas = Canvas(bmp)
        val w = bmp.width.toFloat()
        val h = bmp.height.toFloat()

        // Reuse paints; avoid creating new Paint objects per refresh.
        contentPaint.color = Color.parseColor("#CC0D141C")
        strokePaint.style = Paint.Style.STROKE
        strokePaint.color = Color.parseColor("#404FE3FF")
        strokePaint.strokeWidth = 2f
        fontPaint.color = Color.parseColor("#D8F6FF")
        fontPaint.typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        overlayPaint.color = Color.parseColor("#F0141F2B")
        overlayStroke.style = Paint.Style.STROKE
        overlayStroke.color = Color.parseColor("#FF7AF0FF")
        overlayStroke.strokeWidth = 3f

        canvas.drawColor(Color.TRANSPARENT)

        // Panel background with rounded corners and gradient.
        val panelRect = panelRect.apply { set(w * 0.02f, h * 0.02f, w * 0.98f, h * 0.98f) }
        panelPaint.shader = LinearGradient(
            0f, 0f, 0f, h,
            Color.parseColor("#E6101A24"),
            Color.parseColor("#E6050A10"),
            Shader.TileMode.CLAMP
        )
        canvas.drawRoundRect(panelRect, 42f, 42f, panelPaint)
        panelPaint.shader = null
        panelPaint.style = Paint.Style.STROKE
        panelPaint.color = Color.parseColor("#804FE3FF")
        panelPaint.strokeWidth = 3f
        canvas.drawRoundRect(panelRect, 42f, 42f, panelPaint)
        panelPaint.style = Paint.Style.FILL

        // Header
        textPaint.textSize = h * 0.075f
        canvas.drawText("QuestBox OS", w * 0.06f, h * 0.14f, textPaint)

        subTextPaint.textSize = h * 0.038f
        canvas.drawText("Spatial Dashboard • VR Box Mode", w * 0.06f, h * 0.20f, subTextPaint)

        // Status chips
        drawChip(canvas, w * 0.58f, h * 0.08f, w * 0.12f, h * 0.07f, "FPS $fps")
        drawChip(canvas, w * 0.72f, h * 0.08f, w * 0.22f, h * 0.07f, handStatus)
        val pt = if (passthrough) "Passthrough ON" else "Virtual ON"
        drawChip(canvas, w * 0.58f, h * 0.17f, w * 0.36f, h * 0.06f, pt)
        val hs = if (questHands) "Quest Hands" else "Skeleton"
        drawChip(canvas, w * 0.06f, h * 0.17f, w * 0.22f, h * 0.06f, hs)

        // Content card (browser placeholder / info)
        val contentRect = RectF(w * 0.06f, h * 0.28f, w * 0.94f, h * 0.66f)
        canvas.drawRoundRect(contentRect, 24f, 24f, contentPaint)
        canvas.drawRoundRect(contentRect, 24f, 24f, strokePaint)

        textPaint.textSize = h * 0.048f
        canvas.drawText("Painel Espacial", w * 0.09f, h * 0.35f, textPaint)
        subTextPaint.textSize = h * 0.034f
        val baseY = h * 0.42f - scrollOffset * h * 0.15f
        for ((i, line) in lines.withIndex()) {
            val y = baseY + i * h * 0.055f
            if (y > h * 0.30f && y < h * 0.63f) {
                canvas.drawText(line, w * 0.09f, y, subTextPaint)
            }
        }

        // Buttons
        for (btn in buttons) {
            drawButton(canvas, btn, w, h)
        }

        // Palm menu overlay indicator
        if (palmMenuOpen) {
            val menuRect = RectF(w * 0.30f, h * 0.22f, w * 0.70f, h * 0.56f)
            canvas.drawRoundRect(menuRect, 28f, 28f, overlayPaint)
            canvas.drawRoundRect(menuRect, 28f, 28f, overlayStroke)
            textPaint.textSize = h * 0.05f
            canvas.drawText("Palm Menu", w * 0.40f, h * 0.30f, textPaint)
            subTextPaint.textSize = h * 0.034f
            canvas.drawText("Passthrough: ${if (passthrough) "ON" else "OFF"}", w * 0.36f, h * 0.38f, subTextPaint)
            canvas.drawText("FPS: $fps", w * 0.36f, h * 0.44f, subTextPaint)
            canvas.drawText("Hand: $handStatus", w * 0.36f, h * 0.50f, subTextPaint)
            canvas.drawText("Modelo: ${if (questHands) "Quest" else "Skeleton"}", w * 0.36f, h * 0.54f, subTextPaint)
        }

        // Footer hint
        subTextPaint.textSize = h * 0.028f
        subTextPaint.color = Color.parseColor("#88A9BF")
        canvas.drawText("QuestBox OS • OpenGL ES 3.2 • MediaPipe Hands • 3DoF Head Tracking", w * 0.06f, h * 0.94f, subTextPaint)
        subTextPaint.color = Color.parseColor("#B0D7E6")
    }

    private fun drawChip(canvas: Canvas, x: Float, y: Float, w: Float, h: Float, text: String) {
        val r = chipRect.apply { set(x, y, x + w, y + h) }
        canvas.drawRoundRect(r, h / 2f, h / 2f, chipPaint)
        fontPaint.textSize = h * 0.45f
        canvas.drawText(text, x + h * 0.35f, y + h * 0.66f, fontPaint)
    }

    private fun drawButton(canvas: Canvas, btn: UiButton, w: Float, h: Float) {
        val r = buttonRect.apply { set(btn.rect.left * w, btn.rect.top * h, btn.rect.right * w, btn.rect.bottom * h) }
        canvas.drawRoundRect(r, 18f, 18f, buttonPaint)
        canvas.drawRoundRect(r, 18f, 18f, buttonStroke)
        textPaint.textSize = h * 0.038f
        val tw = textPaint.measureText(btn.label)
        canvas.drawText(btn.label, r.centerX() - tw / 2f, r.centerY() + h * 0.013f, textPaint)
    }

    fun handleHit(u: Float, v: Float) {
        for (btn in buttons) {
            if (btn.rect.contains(u, v)) {
                lastAction = btn.id
                if (btn.id == Action.TOGGLE_PASSTHROUGH) {
                    passthrough = !passthrough
                } else if (btn.id == Action.TOGGLE_HAND_STYLE) {
                    questHands = !questHands
                }
                return
            }
        }
        lastAction = Action.NONE
    }

    /**
     * Magnetic snap: if the ray/point is near a button, return the button center.
     * Gives the "magnetic ray" feel.
     */
    fun magneticSnap(u: Float, v: Float): Pair<Float, Float> {
        var best: Pair<Float, Float> = u to v
        var bestDist = 0.08f // snap radius in UV space
        for (btn in buttons) {
            val cx = btn.rect.centerX()
            val cy = btn.rect.centerY()
            val d = abs(u - cx) + abs(v - cy)
            if (d < bestDist) {
                bestDist = d
                best = cx to cy
            }
        }
        // Also allow slight snap when inside expanded bounds.
        for (btn in buttons) {
            val expanded = chipRect.apply { set(btn.rect); inset(-0.02f, -0.02f) }
            if (expanded.contains(u, v)) {
                return btn.rect.centerX() to btn.rect.centerY()
            }
        }
        return best
    }

    fun scrollBy(delta: Float) {
        scrollOffset = (scrollOffset + delta).coerceIn(0f, 2.0f)
    }
}
