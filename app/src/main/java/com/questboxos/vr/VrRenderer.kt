package com.questboxos.vr

import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES11Ext
import android.opengl.GLES32
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import android.os.SystemClock
import android.view.MotionEvent
import com.questboxos.audio.SpatialAudio
import com.questboxos.tracking.CameraFrameProvider
import com.questboxos.tracking.GestureBits
import com.questboxos.tracking.GestureBridge
import com.questboxos.tracking.HandState
import com.questboxos.tracking.HeadTracker
import com.questboxos.ui.SpatialUiState
import com.questboxos.util.AppConfig
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.max

/**
 * Main OpenGL ES 3.2 stereoscopic renderer.
 * - Renders side-by-side (SBS) views with lens distortion (barrel) and chromatic aberration.
 * - Draws passthrough background (camera texture) or virtual grid environment.
 * - Draws spatial UI panel and virtual hands with Fresnel shader.
 * - Polls hand state from GestureBridge (fed by MediaPipe+native pipeline).
 */
class VrRenderer(
    private val context: Context,
    private val headTracker: HeadTracker,
    private val spatialAudio: SpatialAudio
) : GLSurfaceView.Renderer {

    val gestureBridge = GestureBridge()
    val uiState = SpatialUiState()

    @Volatile private var cameraFrameProvider: CameraFrameProvider? = null
    @Volatile private var pendingRecenter = false

    // Callbacks to Activity/HUD
    var onFpsUpdate: ((Int) -> Unit)? = null
    var onStatusUpdate: ((String) -> Unit)? = null

    // Timing / FPS
    private var frameCount = 0
    private var lastFpsTime = SystemClock.uptimeMillis()
    private var lastFrameTime = SystemClock.uptimeMillis()
    @Volatile var currentFps: Int = 0
        private set

    // Cached uniform/attrib locations (glGet* is surprisingly expensive per frame).
    private var passthroughLocPos = -1; private var passthroughLocUv = -1
    private var passthroughLocTex = -1; private var passthroughLocK1 = -1
    private var passthroughLocK2 = -1; private var passthroughLocCA = -1
    private var passthroughLocEye = -1; private var passthroughLocStereo = -1

    private var panelLocMvp = -1; private var panelLocTex = -1; private var panelLocAlpha = -1
    private var panelLocPos = -1; private var panelLocUv = -1

    private var handLocMvp = -1; private var handLocColor = -1; private var handLocPinch = -1
    private var handLocAlpha = -1; private var handLocPos = -1

    private var meshLocMvp = -1; private var meshLocColor = -1; private var meshLocAlpha = -1
    private var meshLocPinch = -1; private var meshLocPos = -1; private var meshLocNormal = -1; private var meshLocUv = -1

    private var gridLocMvp = -1; private var gridLocColor = -1; private var gridLocPos = -1
    private var rayLocMvp = -1; private var rayLocColor = -1; private var rayLocPos = -1

    // GL resources
    private var cameraTextureId = 0
    private var cameraTexAllocated = false
    private var cameraTexW = 0
    private var cameraTexH = 0
    private var panelTextureId = 0
    private var panelBitmap: Bitmap? = null
    private var panelDirty = true
    private var panelTextureAllocated = false
    private var lastUiRefreshMs = 0L

    private var passthroughProgram = 0
    private var panelProgram = 0
    private var handProgram = 0
    private var handMeshProgram = 0
    private var gridProgram = 0
    private var rayProgram = 0

    // Fullscreen quad (for passthrough/distortion in eye space)
    private lateinit var quadVbo: FloatBuffer
    private var quadVao = 0

    // Matrices
    private val headMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val projMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val tempMatrix = FloatArray(16)
    private val viewTmpMatrix = FloatArray(16)
    private val identityMatrix = FloatArray(16).also { Matrix.setIdentityM(it, 0) }

    // Panel transform in world space
    private val panelDistance = 1.6f
    private val panelWidth = 1.2f
    private val panelHeight = 0.72f

    // Screen dims
    private var screenW = 1
    private var screenH = 1

    // Hand mesh buffers (reused to avoid per-frame allocations).
    private val handVerts = FloatArray(21 * 3)
    private val handVertexBuf: FloatBuffer = ByteBuffer.allocateDirect(21 * 3 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val boneVerts = FloatArray(48 * 3) // 24 connections * 2 endpoints
    private val boneBuf: FloatBuffer = ByteBuffer.allocateDirect(48 * 3 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    // Ray vertex buffer (2 vertices)
    private val rayVertsArr = FloatArray(6)
    private val rayBuf: FloatBuffer = ByteBuffer.allocateDirect(2 * 3 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    // Panel quad buffer (4 vertices * 5 floats)
    private val panelVertsArr = FloatArray(4 * 5)
    private val panelBuf: FloatBuffer = ByteBuffer.allocateDirect(4 * 5 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    // Grid buffer (preallocated)
    private val gridLineCount = 41 // 0..40
    private val gridVerts = FloatArray((gridLineCount * 4) * 3)
    private val gridBuf: FloatBuffer = ByteBuffer.allocateDirect((gridLineCount * 4) * 3 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private var gridBuilt = false

    // Meta Quest-style hand mesh (tessellated capsules per bone), preallocated.
    // 15 bones * SEGMENTS rings * (RADIAL+1) verts * (3+3+2) floats
    private val boneCapsuleVerts = FloatArray(HAND_BONES.size * MESH_SEGMENTS * (MESH_RADIAL + 1) * 8)
    private val boneCapsuleBuf: FloatBuffer = ByteBuffer.allocateDirect(boneCapsuleVerts.size * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val boneIndices = IntArray(HAND_BONES.size * (MESH_SEGMENTS - 1) * MESH_RADIAL * 6)

    // GPU buffers for Quest hand mesh (allocated once; updated with glBufferSubData).
    private val meshBuffers = IntArray(3) // [VAO, VBO, IBO]
    private var meshBuffersBuilt = false
    @Volatile var currentHandStyle: Int = HAND_STYLE_QUEST

    fun bindCameraSource(provider: CameraFrameProvider) {
        cameraFrameProvider = provider
    }

    fun requestRecenter() {
        pendingRecenter = true
    }

    fun setHandStyle(style: Int) {
        currentHandStyle = if (style == HAND_STYLE_SKELETON || style == HAND_STYLE_QUEST) style else HAND_STYLE_QUEST
        panelDirty = true
        onStatusUpdate?.invoke(buildHandStatus() + " - " + if (currentHandStyle == HAND_STYLE_QUEST) "Quest Hands" else "Skeleton")
    }

    fun onTouchFallback(event: MotionEvent) {
        // Simple fallback for non-VR testing: tap triggers recenter.
        if (event.action == MotionEvent.ACTION_UP) {
            pendingRecenter = true
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES32.glClearColor(0.02f, 0.03f, 0.05f, 1f)
        GLES32.glEnable(GLES32.GL_DEPTH_TEST)
        GLES32.glEnable(GLES32.GL_BLEND)
        GLES32.glBlendFunc(GLES32.GL_SRC_ALPHA, GLES32.GL_ONE_MINUS_SRC_ALPHA)
        GLES32.glDisable(GLES32.GL_CULL_FACE)

        cameraTextureId = createTexture()
        panelTextureId = createTexture()

        passthroughProgram = buildProgram(PASSTHROUGH_VS, PASSTHROUGH_FS)
        panelProgram = buildProgram(PANEL_VS, PANEL_FS)
        handProgram = buildProgram(HAND_VS, HAND_FS)
        handMeshProgram = buildProgram(HAND_MESH_VS, HAND_MESH_FS)
        gridProgram = buildProgram(GRID_VS, GRID_FS)
        rayProgram = buildProgram(RAY_VS, RAY_FS)

        cacheLocations()
        meshBuffersBuilt = false

        createQuad()
        panelBitmap = uiState.renderPanelBitmap(1024, 640)
        panelDirty = false
        uploadPanelTexture()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        screenW = max(1, width)
        screenH = max(1, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = SystemClock.uptimeMillis()
        val dt = ((now - lastFrameTime).coerceAtLeast(1)).toFloat() / 1000f
        lastFrameTime = now

        updateFps(now)
        if (pendingRecenter) {
            headTracker.recenter()
            pendingRecenter = false
        }

        // Poll hand tracking (native prediction + edge detection).
        gestureBridge.pollNative()
        handleGestures()

        // Update camera texture if new frame available.
        updateCameraTexture()

        // Update panel texture if UI changed.
        if (panelDirty) uploadPanelTexture()

        GLES32.glClear(GLES32.GL_COLOR_BUFFER_BIT or GLES32.GL_DEPTH_BUFFER_BIT)

        headTracker.getHeadMatrix(headMatrix)

        val halfW = screenW / 2
        // Left eye
        GLES32.glViewport(0, 0, halfW, screenH)
        renderEye(-AppConfig.ipdMeters * 0.5f, halfW, screenH)
        // Right eye
        GLES32.glViewport(halfW, 0, screenW - halfW, screenH)
        renderEye(AppConfig.ipdMeters * 0.5f, screenW - halfW, screenH)

        // Restore full viewport (not strictly needed)
        GLES32.glViewport(0, 0, screenW, screenH)
    }

    private fun renderEye(eyeOffsetX: Float, vpW: Int, vpH: Int) {
        val aspect = vpW.toFloat() / vpH.toFloat()
        Matrix.perspectiveM(projMatrix, 0, AppConfig.eyeFovDegrees, aspect, 0.05f, 100f)

        // View = inverse(head rotation) * translation(-eyeOffset)
        Matrix.setIdentityM(viewMatrix, 0)
        Matrix.translateM(viewMatrix, 0, -eyeOffsetX, 0f, 0f)
        // Apply head rotation (invert because we move the world opposite to head).
        val invHead = tempMatrix
        Matrix.invertM(invHead, 0, headMatrix, 0)
        Matrix.multiplyMM(viewTmpMatrix, 0, viewMatrix, 0, invHead, 0)
        System.arraycopy(viewTmpMatrix, 0, viewMatrix, 0, 16)

        Matrix.multiplyMM(vpMatrix, 0, projMatrix, 0, viewMatrix, 0)

        // Background: passthrough or virtual grid.
        if (AppConfig.passthroughEnabled && cameraFrameProvider?.hasFrame() == true) {
            drawPassthrough(eyeOffsetX)
        } else {
            drawGrid()
        }

        // Spatial panel.
        drawPanel()

        // Hands and rays.
        drawHand(gestureBridge.leftHand)
        drawHand(gestureBridge.rightHand)
        if (currentHandStyle == HAND_STYLE_QUEST) drawHandSkeletonOverlay(gestureBridge.leftHand)
        if (currentHandStyle == HAND_STYLE_QUEST) drawHandSkeletonOverlay(gestureBridge.rightHand)
        drawInteractionRay(gestureBridge.activeHand())
    }

    private fun drawPassthrough(eyeOffsetX: Float) {
        GLES32.glDisable(GLES32.GL_DEPTH_TEST)
        GLES32.glUseProgram(passthroughProgram)

        GLES32.glActiveTexture(GLES32.GL_TEXTURE0)
        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, cameraTextureId)
        GLES32.glUniform1i(passthroughLocTex, 0)
        GLES32.glUniform1f(passthroughLocK1, AppConfig.lensDistortionK1)
        GLES32.glUniform1f(passthroughLocK2, AppConfig.lensDistortionK2)
        GLES32.glUniform1f(passthroughLocCA, AppConfig.chromaticAberration)
        GLES32.glUniform1f(passthroughLocEye, eyeOffsetX)
        // Small stereo offset to simulate depth from mono camera (adjustable).
        val stereo = if (eyeOffsetX < 0) -AppConfig.passthroughStereoOffset else AppConfig.passthroughStereoOffset
        GLES32.glUniform1f(passthroughLocStereo, stereo)

        bindQuad(passthroughLocPos, passthroughLocUv)
        GLES32.glDrawArrays(GLES32.GL_TRIANGLE_STRIP, 0, 4)
        unbindQuad(passthroughLocPos, passthroughLocUv)

        GLES32.glEnable(GLES32.GL_DEPTH_TEST)
    }

    private fun drawGrid() {
        GLES32.glUseProgram(gridProgram)

        if (!gridBuilt) {
            val lines = 40
            val step = 0.5f
            val size = lines * step
            var i = 0
            var p = -size / 2f
            for (n in 0..lines) {
                // lines along X
                gridVerts[i++] = -size / 2f; gridVerts[i++] = -1.2f; gridVerts[i++] = p
                gridVerts[i++] = size / 2f;  gridVerts[i++] = -1.2f; gridVerts[i++] = p
                // lines along Z
                gridVerts[i++] = p; gridVerts[i++] = -1.2f; gridVerts[i++] = -size / 2f
                gridVerts[i++] = p; gridVerts[i++] = -1.2f; gridVerts[i++] = size / 2f
                p += step
            }
            gridBuf.clear()
            gridBuf.put(gridVerts).position(0)
            gridBuilt = true
        }

        GLES32.glUniformMatrix4fv(gridLocMvp, 1, false, vpMatrix, 0)
        GLES32.glUniform4f(gridLocColor, 0.12f, 0.45f, 0.55f, 0.35f)
        GLES32.glEnableVertexAttribArray(gridLocPos)
        gridBuf.position(0)
        GLES32.glVertexAttribPointer(gridLocPos, 3, GLES32.GL_FLOAT, false, 0, gridBuf)
        GLES32.glLineWidth(1f)
        GLES32.glDrawArrays(GLES32.GL_LINES, 0, gridVerts.size / 3)
        GLES32.glDisableVertexAttribArray(gridLocPos)
    }

    private fun drawPanel() {
        GLES32.glUseProgram(panelProgram)

        Matrix.setIdentityM(modelMatrix, 0)
        // Place panel in front of user at head-recenter origin (world space).
        Matrix.translateM(modelMatrix, 0, 0f, 0.0f, -panelDistance)
        // Slight tilt
        Matrix.rotateM(modelMatrix, 0, -5f, 1f, 0f, 0f)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)

        GLES32.glUniformMatrix4fv(panelLocMvp, 1, false, mvpMatrix, 0)
        GLES32.glActiveTexture(GLES32.GL_TEXTURE0)
        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, panelTextureId)
        GLES32.glUniform1i(panelLocTex, 0)
        GLES32.glUniform1f(panelLocAlpha, 0.95f)

        // Build panel quad in local space (reuse buffer).
        val hw = panelWidth / 2f
        val hh = panelHeight / 2f
        var i = 0
        // x,y,z,u,v
        panelVertsArr[i++] = -hw; panelVertsArr[i++] = -hh; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 1f
        panelVertsArr[i++] =  hw; panelVertsArr[i++] = -hh; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 1f; panelVertsArr[i++] = 1f
        panelVertsArr[i++] = -hw; panelVertsArr[i++] =  hh; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 0f
        panelVertsArr[i++] =  hw; panelVertsArr[i++] =  hh; panelVertsArr[i++] = 0f; panelVertsArr[i++] = 1f; panelVertsArr[i] = 0f
        panelBuf.clear()
        panelBuf.put(panelVertsArr).position(0)

        GLES32.glEnableVertexAttribArray(panelLocPos)
        GLES32.glEnableVertexAttribArray(panelLocUv)
        panelBuf.position(0)
        GLES32.glVertexAttribPointer(panelLocPos, 3, GLES32.GL_FLOAT, false, 5 * 4, panelBuf)
        panelBuf.position(3)
        GLES32.glVertexAttribPointer(panelLocUv, 2, GLES32.GL_FLOAT, false, 5 * 4, panelBuf)
        GLES32.glDrawArrays(GLES32.GL_TRIANGLE_STRIP, 0, 4)
        GLES32.glDisableVertexAttribArray(panelLocPos)
        GLES32.glDisableVertexAttribArray(panelLocUv)
    }

    private fun drawHand(hand: HandState) {
        if (currentHandStyle == HAND_STYLE_QUEST) {
            drawQuestHand(hand)
            return
        }
        drawSkeletonHand(hand)
    }

    private fun drawSkeletonHand(hand: HandState) {
        if (!hand.tracked && hand.ageMs > AppConfig.handOcclusionGraceMs) return
        // Fade out based on age for occlusion fallback.
        val ageFactor = (1f - (hand.ageMs / (AppConfig.handOcclusionGraceMs + 1f))).coerceIn(0f, 1f)
        val alpha = if (hand.tracked) 0.75f else 0.35f * ageFactor

        GLES32.glUseProgram(handProgram)

        Matrix.setIdentityM(modelMatrix, 0)
        // Hand landmarks are in normalized camera space (0..1). Map to world space in front of user.
        // This is a simplified mapping for VR Box demo: X/Y centered, Z mapped to depth.
        Matrix.translateM(modelMatrix, 0, 0f, 0f, -panelDistance + 0.2f)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)

        GLES32.glUniformMatrix4fv(handLocMvp, 1, false, mvpMatrix, 0)
        // Color shifts toward green as pinch increases.
        val r = 0.35f * (1f - hand.pinchStrength) + 0.2f * hand.pinchStrength
        val g = 0.85f * (1f - hand.pinchStrength) + 1.0f * hand.pinchStrength
        val b = 1.0f * (1f - hand.pinchStrength) + 0.4f * hand.pinchStrength
        GLES32.glUniform4f(handLocColor, r, g, b, alpha)
        GLES32.glUniform1f(handLocPinch, hand.pinchStrength)
        GLES32.glUniform1f(handLocAlpha, alpha)

        // Draw landmarks as points (reuse buffers).
        for (i in 0 until 21) {
            // Map normalized [0..1] to local meters around panel center.
            val nx = hand.landmarks[i * 3 + 0]
            val ny = hand.landmarks[i * 3 + 1]
            val nz = hand.landmarks[i * 3 + 2]
            handVerts[i * 3 + 0] = (nx - 0.5f) * 1.2f
            handVerts[i * 3 + 1] = (0.5f - ny) * 0.8f
            handVerts[i * 3 + 2] = (-nz) * 0.4f
        }
        handVertexBuf.clear()
        handVertexBuf.put(handVerts).position(0)
        GLES32.glEnableVertexAttribArray(handLocPos)
        handVertexBuf.position(0)
        GLES32.glVertexAttribPointer(handLocPos, 3, GLES32.GL_FLOAT, false, 0, handVertexBuf)
        GLES32.glLineWidth(3f)
        GLES32.glDrawArrays(GLES32.GL_POINTS, 0, 21)

        // Draw bones as lines.
        drawHandBones(handLocPos)
        GLES32.glDisableVertexAttribArray(handLocPos)
    }

    /**
     * Quest hand: subtle rig lines on top of the mesh so pinch/joints stay readable.
     */
    private fun drawHandSkeletonOverlay(hand: HandState) {
        if (!hand.tracked && hand.ageMs > AppConfig.handOcclusionGraceMs) return
        // Rebuild rig lines from the same landmark mapping used by the mesh.
        var k = 0
        for (idx in HAND_CONNECTIONS) {
            val nx = hand.landmarks[idx * 3 + 0]
            val ny = hand.landmarks[idx * 3 + 1]
            val nz = hand.landmarks[idx * 3 + 2]
            boneVerts[k++] = (nx - 0.5f) * 1.2f
            boneVerts[k++] = (0.5f - ny) * 0.8f
            boneVerts[k++] = (-nz) * 0.4f
        }
        boneBuf.clear()
        boneBuf.put(boneVerts, 0, k).position(0)

        GLES32.glUseProgram(handProgram)
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, 0f, 0f, -panelDistance + 0.2f)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)
        GLES32.glUniformMatrix4fv(handLocMvp, 1, false, mvpMatrix, 0)
        val a = (1f - hand.pinchStrength) * 0.55f
        GLES32.glUniform4f(handLocColor, a, 1f, 0.95f, a)
        GLES32.glUniform1f(handLocAlpha, a)
        GLES32.glUniform1f(handLocPinch, hand.pinchStrength)

        GLES32.glEnableVertexAttribArray(handLocPos)
        boneBuf.position(0)
        GLES32.glVertexAttribPointer(handLocPos, 3, GLES32.GL_FLOAT, false, 0, boneBuf)
        GLES32.glLineWidth(1f)
        GLES32.glDrawArrays(GLES32.GL_LINES, 0, HAND_CONNECTIONS.size)
        GLES32.glDisableVertexAttribArray(handLocPos)
    }

    private fun drawHandBones(posLoc: Int) {
        // MediaPipe hand connections (ensure the point buffer owns the generated rig geometry).
        handVertexBuf.clear()
        handVertexBuf.put(handVerts).position(0)
        val connections = HAND_CONNECTIONS
        var k = 0
        for (idx in connections) {
            boneVerts[k++] = handVerts[idx * 3]
            boneVerts[k++] = handVerts[idx * 3 + 1]
            boneVerts[k++] = handVerts[idx * 3 + 2]
        }
        boneBuf.clear()
        boneBuf.put(boneVerts, 0, k).position(0)
        GLES32.glVertexAttribPointer(posLoc, 3, GLES32.GL_FLOAT, false, 0, boneBuf)
        GLES32.glDrawArrays(GLES32.GL_LINES, 0, connections.size)
    }

    private fun buildMeshBuffers() {
        // Indices
        var idx = 0
        for (b in 0 until HAND_BONES.size / 2) {
            val base = b * MESH_SEGMENTS * (MESH_RADIAL + 1)
            for (s in 0 until MESH_SEGMENTS - 1) {
                for (r in 0 until MESH_RADIAL) {
                    val a = base + s * (MESH_RADIAL + 1) + r
                    val c = a + (MESH_RADIAL + 1)
                    boneIndices[idx++] = a
                    boneIndices[idx++] = c
                    boneIndices[idx++] = a + 1
                    boneIndices[idx++] = a + 1
                    boneIndices[idx++] = c
                    boneIndices[idx++] = c + 1
                }
            }
        }
        val indexBuf = ByteBuffer.allocateDirect(boneIndices.size * 4)
            .order(ByteOrder.nativeOrder()).asIntBuffer()
        indexBuf.put(boneIndices).position(0)

        GLES32.glGenVertexArrays(1, meshBuffers, 0)
        GLES32.glGenBuffers(2, meshBuffers, 1)
        GLES32.glBindVertexArray(meshBuffers[0])
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, meshBuffers[1])
        GLES32.glBufferData(
            GLES32.GL_ARRAY_BUFFER,
            boneCapsuleVerts.size * 4,
            null,
            GLES32.GL_DYNAMIC_DRAW
        )
        GLES32.glBindBuffer(GLES32.GL_ELEMENT_ARRAY_BUFFER, meshBuffers[2])
        GLES32.glBufferData(
            GLES32.GL_ELEMENT_ARRAY_BUFFER,
            boneIndices.size * 4,
            indexBuf,
            GLES32.GL_STATIC_DRAW
        )

        val stride = 8 * 4
        GLES32.glEnableVertexAttribArray(meshLocPos)
        GLES32.glVertexAttribPointer(meshLocPos, 3, GLES32.GL_FLOAT, false, stride, 0)
        GLES32.glEnableVertexAttribArray(meshLocNormal)
        GLES32.glVertexAttribPointer(meshLocNormal, 3, GLES32.GL_FLOAT, false, stride, 3 * 4)
        GLES32.glEnableVertexAttribArray(meshLocUv)
        GLES32.glVertexAttribPointer(meshLocUv, 2, GLES32.GL_FLOAT, false, stride, 6 * 4)
        GLES32.glBindVertexArray(0)
    }

    /**
     * Meta Quest-style hand: rounded capsules for each bone chain plus a soft translucent palm.
     * Geometry is generated once (indices) and updated per frame into preallocated buffers.
     */
    private fun drawQuestHand(hand: HandState) {
        if (!hand.tracked && hand.ageMs > AppConfig.handOcclusionGraceMs) return
        val ageFactor = (1f - (hand.ageMs / (AppConfig.handOcclusionGraceMs + 1f))).coerceIn(0f, 1f)
        val alpha = if (hand.tracked) 0.78f else 0.32f * ageFactor

        // Build landmark positions in hand-local space (reuse buffer).
        for (i in 0 until 21) {
            val nx = hand.landmarks[i * 3 + 0]
            val ny = hand.landmarks[i * 3 + 1]
            val nz = hand.landmarks[i * 3 + 2]
            handVerts[i * 3 + 0] = (nx - 0.5f) * 1.2f
            handVerts[i * 3 + 1] = (0.5f - ny) * 0.8f
            handVerts[i * 3 + 2] = (-nz) * 0.4f
        }

        if (!meshBuffersBuilt) {
            buildMeshBuffers()
            meshBuffersBuilt = true
        }

        // Generate capsule geometry: pos(3) + normal(3) + uv(2) = 8 floats/vertex.
        var v = 0
        var b = 0
        while (b < HAND_BONES.size) {
            val aIdx = HAND_BONES[b]
            val cIdx = HAND_BONES[b + 1]
            val ax = handVerts[aIdx * 3]; val ay = handVerts[aIdx * 3 + 1]; val az = handVerts[aIdx * 3 + 2]
            val cx = handVerts[cIdx * 3]; val cy = handVerts[cIdx * 3 + 1]; val cz = handVerts[cIdx * 3 + 2]

            var dx = cx - ax; var dy = cy - ay; var dz = cz - az
            val len = kotlin.math.sqrt(dx*dx + dy*dy + dz*dz).coerceAtLeast(1e-5f)
            dx /= len; dy /= len; dz /= len
            // Build orthonormal basis.
            var ux = 0f; var uy = 1f; var uz = 0f
            if (kotlin.math.abs(dy) > 0.9f) { ux = 1f; uy = 0f; uz = 0f }
            var rx = dy * uz - dz * uy
            var ry = dz * ux - dx * uz
            var rz = dx * uy - dy * ux
            var rl = kotlin.math.sqrt(rx*rx + ry*ry + rz*rz).coerceAtLeast(1e-5f)
            rx /= rl; ry /= rl; rz /= rl
            val sx = dy * rz - dz * ry
            val sy = dz * rx - dx * rz
            val sz = dx * ry - dy * rx

            val isPalm = b >= 20 // last 3 connections (6 indices) are palm bars
            val radius = if (isPalm) 0.010f else 0.0075f

            for (s in 0 until MESH_SEGMENTS) {
                val t = s.toFloat() / (MESH_SEGMENTS - 1).toFloat()
                val px = ax + dx * len * t
                val py = ay + dy * len * t
                val pz = az + dz * len * t
                for (r in 0..MESH_RADIAL) {
                    val ang = (r.toFloat() / MESH_RADIAL.toFloat()) * 2f * Math.PI.toFloat()
                    val ca = kotlin.math.cos(ang)
                    val sa = kotlin.math.sin(ang)
                    val nx = rx * ca + sx * sa
                    val ny = ry * ca + sy * sa
                    val nz = rz * ca + sz * sa
                    boneCapsuleVerts[v++] = px + nx * radius
                    boneCapsuleVerts[v++] = py + ny * radius
                    boneCapsuleVerts[v++] = pz + nz * radius
                    boneCapsuleVerts[v++] = nx
                    boneCapsuleVerts[v++] = ny
                    boneCapsuleVerts[v++] = nz
                    boneCapsuleVerts[v++] = t
                    boneCapsuleVerts[v++] = r.toFloat() / MESH_RADIAL.toFloat()
                }
            }
            b += 2
        }

        boneCapsuleBuf.clear()
        boneCapsuleBuf.put(boneCapsuleVerts, 0, v).position(0)

        GLES32.glUseProgram(handMeshProgram)

        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, 0f, 0f, -panelDistance + 0.2f)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)

        GLES32.glUniformMatrix4fv(meshLocMvp, 1, false, mvpMatrix, 0)
        val p = hand.pinchStrength
        GLES32.glUniform4f(meshLocColor, 0.28f + 0.25f*p, 0.82f + 0.18f*p, 1.0f - 0.45f*p, 1f)
        GLES32.glUniform1f(meshLocAlpha, alpha)
        GLES32.glUniform1f(meshLocPinch, p)

        // Update only the dynamic vertex data (GPU buffers + VAO created once).
        GLES32.glBindVertexArray(meshBuffers[0])
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, meshBuffers[1])
        GLES32.glBufferSubData(GLES32.GL_ARRAY_BUFFER, 0, v * 4, boneCapsuleBuf)
        GLES32.glDrawElements(GLES32.GL_TRIANGLES, boneIndices.size, GLES32.GL_UNSIGNED_INT, 0)
        GLES32.glBindVertexArray(0)
    }

    private fun drawInteractionRay(hand: HandState?) {
        if (hand == null || !hand.tracked) return
        GLES32.glUseProgram(rayProgram)

        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, 0f, 0f, -panelDistance + 0.2f)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)
        GLES32.glUniformMatrix4fv(rayLocMvp, 1, false, mvpMatrix, 0)

        val pinched = hand.hasGesture(GestureBits.PINCH)
        if (pinched) GLES32.glUniform4f(rayLocColor, 0.3f, 1.0f, 0.6f, 0.9f)
        else GLES32.glUniform4f(rayLocColor, 0.4f, 0.85f, 1.0f, 0.6f)

        // Ray from index tip forward into scene (simplified mapped coords).
        val tipIdx = 8
        val ox = (hand.landmarks[tipIdx * 3 + 0] - 0.5f) * 1.2f
        val oy = (0.5f - hand.landmarks[tipIdx * 3 + 1]) * 0.8f
        val oz = (-hand.landmarks[tipIdx * 3 + 2]) * 0.4f
        val dirX = hand.rayDir[0]
        val dirY = -hand.rayDir[1]
        val dirZ = -kotlin.math.abs(hand.rayDir[2]).coerceAtLeast(0.2f)
        val len = 1.5f

        rayVertsArr[0] = ox; rayVertsArr[1] = oy; rayVertsArr[2] = oz
        rayVertsArr[3] = ox + dirX * len; rayVertsArr[4] = oy + dirY * len; rayVertsArr[5] = oz + dirZ * len
        rayBuf.clear()
        rayBuf.put(rayVertsArr).position(0)
        GLES32.glEnableVertexAttribArray(rayLocPos)
        GLES32.glVertexAttribPointer(rayLocPos, 3, GLES32.GL_FLOAT, false, 0, rayBuf)
        GLES32.glLineWidth(2f)
        GLES32.glDrawArrays(GLES32.GL_LINES, 0, 2)
        GLES32.glDisableVertexAttribArray(rayLocPos)
    }

    private fun handleGestures() {
        val now = SystemClock.uptimeMillis()
        // Recenter gesture (fist hold) or pending request.
        if (gestureBridge.consumeRecenter()) {
            pendingRecenter = true
            spatialAudio.playClick()
        }

        // Palm menu toggle.
        if (gestureBridge.consumePalmMenuToggle()) {
            uiState.palmMenuOpen = !uiState.palmMenuOpen
            panelDirty = true
            spatialAudio.playHover()
        }

        // Pinch down -> UI click test.
        if (gestureBridge.consumePinchDown()) {
            val hand = gestureBridge.activeHand()
            if (hand != null) {
                val hit = hitTestPanel(hand)
                if (hit != null) {
                    uiState.handleHit(hit.first, hit.second)
                    val action = uiState.lastAction
                    uiState.lastAction = SpatialUiState.Action.NONE
                    panelDirty = true
                    spatialAudio.playClick()
                    // Handle special actions.
                    when (action) {
                        SpatialUiState.Action.RECENTER -> pendingRecenter = true
                        SpatialUiState.Action.TOGGLE_PASSTHROUGH -> AppConfig.passthroughEnabled = !AppConfig.passthroughEnabled
                        SpatialUiState.Action.RECALIBRATE -> { AppConfig.ipdMeters = 0.062f; AppConfig.lensDistortionK1 = 0.22f }
                        SpatialUiState.Action.TOGGLE_HAND_STYLE -> {
                            currentHandStyle = if (uiState.questHands) HAND_STYLE_QUEST else HAND_STYLE_SKELETON
                        }
                        SpatialUiState.Action.NONE -> {}
                    }
                } else {
                    spatialAudio.hapticTick()
                }
            }
        }

        gestureBridge.consumePinchUp() // consume to keep state clean

        val scroll = gestureBridge.consumeScrollDelta()
        if (kotlin.math.abs(scroll) > 0.0001f) {
            uiState.scrollBy(scroll)
            panelDirty = true
        }

        // Update HUD status string periodically via FPS callback tick.
        uiState.handStatus = buildHandStatus()
        uiState.fps = currentFps
        uiState.passthrough = AppConfig.passthroughEnabled
        uiState.questHands = currentHandStyle == HAND_STYLE_QUEST
        uiState.lastAction = SpatialUiState.Action.NONE
        // Refresh UI at most 5x/s (avoid re-uploading the panel texture every frame).
        if (now - lastUiRefreshMs >= 200) {
            panelDirty = true
            lastUiRefreshMs = now
        }
    }

    private fun buildHandStatus(): String {
        val l = gestureBridge.leftHand
        val r = gestureBridge.rightHand
        val ls = if (l.tracked) "L:${(l.confidence * 100).toInt()}%" else "L:--"
        val rs = if (r.tracked) "R:${(r.confidence * 100).toInt()}%" else "R:--"
        return "$ls $rs"
    }

    /**
     * Simple hit test: project index tip onto panel plane in panel-local coords.
     * Returns (u,v) in 0..1 panel space or null.
     */
    private fun hitTestPanel(hand: HandState): Pair<Float, Float>? {
        val tipIdx = 8
        val nx = hand.landmarks[tipIdx * 3 + 0]
        val ny = hand.landmarks[tipIdx * 3 + 1]
        // Map to panel local coordinates (same mapping as drawHand).
        val lx = (nx - 0.5f) * 1.2f
        val ly = (0.5f - ny) * 0.8f
        val hw = panelWidth / 2f
        val hh = panelHeight / 2f
        if (lx < -hw || lx > hw || ly < -hh || ly > hh) return null
        val u = (lx + hw) / panelWidth
        val v = 1f - ((ly + hh) / panelHeight)
        // Magnetic snap: nudge toward nearest button center if close.
        return uiState.magneticSnap(u, v)
    }

    private fun updateCameraTexture() {
        val provider = cameraFrameProvider ?: return
        val frame = provider.consumeIfNew() ?: return
        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, cameraTextureId)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_S, GLES32.GL_CLAMP_TO_EDGE)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_T, GLES32.GL_CLAMP_TO_EDGE)
        if (!cameraTexAllocated || cameraTexW != frame.width || cameraTexH != frame.height) {
            GLUtils.texImage2D(GLES32.GL_TEXTURE_2D, 0, frame, 0)
            cameraTexAllocated = true
            cameraTexW = frame.width
            cameraTexH = frame.height
        } else {
            GLUtils.texSubImage2D(GLES32.GL_TEXTURE_2D, 0, 0, 0, frame)
        }
    }

    private fun uploadPanelTexture() {
        val bmp = panelBitmap ?: return
        uiState.renderPanelInto(bmp)
        if (!panelTextureAllocated) {
            // Reallocate only if needed; bitmap dimensions are fixed (1024x640).
            GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, panelTextureId)
            GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR)
            GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR)
            GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_S, GLES32.GL_CLAMP_TO_EDGE)
            GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_T, GLES32.GL_CLAMP_TO_EDGE)
            GLUtils.texImage2D(GLES32.GL_TEXTURE_2D, 0, bmp, 0)
            panelTextureAllocated = true
            panelDirty = false
            return
        }
        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, panelTextureId)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_S, GLES32.GL_CLAMP_TO_EDGE)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_T, GLES32.GL_CLAMP_TO_EDGE)
        // texSubImage2D avoids reallocating the texture backing store on every UI refresh.
        GLUtils.texSubImage2D(GLES32.GL_TEXTURE_2D, 0, 0, 0, bmp)
        panelDirty = false
    }

    private fun updateFps(now: Long) {
        frameCount++
        val elapsed = now - lastFpsTime
        if (elapsed >= 1000) {
            currentFps = (frameCount * 1000 / elapsed).toInt()
            frameCount = 0
            lastFpsTime = now
            onFpsUpdate?.invoke(currentFps)
            onStatusUpdate?.invoke(buildHandStatus())
        }
    }

    // ---------------- GL helpers ----------------

    private fun cacheLocations() {
        passthroughLocPos = GLES32.glGetAttribLocation(passthroughProgram, "aPos")
        passthroughLocUv = GLES32.glGetAttribLocation(passthroughProgram, "aUv")
        passthroughLocTex = GLES32.glGetUniformLocation(passthroughProgram, "uTex")
        passthroughLocK1 = GLES32.glGetUniformLocation(passthroughProgram, "uK1")
        passthroughLocK2 = GLES32.glGetUniformLocation(passthroughProgram, "uK2")
        passthroughLocCA = GLES32.glGetUniformLocation(passthroughProgram, "uCA")
        passthroughLocEye = GLES32.glGetUniformLocation(passthroughProgram, "uEyeOffset")
        passthroughLocStereo = GLES32.glGetUniformLocation(passthroughProgram, "uStereoOffset")

        panelLocMvp = GLES32.glGetUniformLocation(panelProgram, "uMvp")
        panelLocTex = GLES32.glGetUniformLocation(panelProgram, "uTex")
        panelLocAlpha = GLES32.glGetUniformLocation(panelProgram, "uAlpha")
        panelLocPos = GLES32.glGetAttribLocation(panelProgram, "aPos")
        panelLocUv = GLES32.glGetAttribLocation(panelProgram, "aUv")

        handLocMvp = GLES32.glGetUniformLocation(handProgram, "uMvp")
        handLocColor = GLES32.glGetUniformLocation(handProgram, "uColor")
        handLocPinch = GLES32.glGetUniformLocation(handProgram, "uPinch")
        handLocAlpha = GLES32.glGetUniformLocation(handProgram, "uAlpha")
        handLocPos = GLES32.glGetAttribLocation(handProgram, "aPos")

        meshLocMvp = GLES32.glGetUniformLocation(handMeshProgram, "uMvp")
        meshLocColor = GLES32.glGetUniformLocation(handMeshProgram, "uColor")
        meshLocAlpha = GLES32.glGetUniformLocation(handMeshProgram, "uAlpha")
        meshLocPinch = GLES32.glGetUniformLocation(handMeshProgram, "uPinch")
        meshLocPos = GLES32.glGetAttribLocation(handMeshProgram, "aPos")
        meshLocNormal = GLES32.glGetAttribLocation(handMeshProgram, "aNormal")
        meshLocUv = GLES32.glGetAttribLocation(handMeshProgram, "aUv")

        gridLocMvp = GLES32.glGetUniformLocation(gridProgram, "uMvp")
        gridLocColor = GLES32.glGetUniformLocation(gridProgram, "uColor")
        gridLocPos = GLES32.glGetAttribLocation(gridProgram, "aPos")

        rayLocMvp = GLES32.glGetUniformLocation(rayProgram, "uMvp")
        rayLocColor = GLES32.glGetUniformLocation(rayProgram, "uColor")
        rayLocPos = GLES32.glGetAttribLocation(rayProgram, "aPos")
    }

    private fun createTexture(): Int {
        val ids = IntArray(1)
        GLES32.glGenTextures(1, ids, 0)
        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, ids[0])
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR)
        return ids[0]
    }

    private fun createQuad() {
        val quad = floatArrayOf(
            // x, y, u, v
            -1f, -1f, 0f, 1f,
             1f, -1f, 1f, 1f,
            -1f,  1f, 0f, 0f,
             1f,  1f, 1f, 0f,
        )
        quadVbo = ByteBuffer.allocateDirect(quad.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        quadVbo.put(quad).position(0)
    }

    private fun bindQuad(posLoc: Int, uvLoc: Int) {
        quadVbo.position(0)
        GLES32.glEnableVertexAttribArray(posLoc)
        GLES32.glVertexAttribPointer(posLoc, 2, GLES32.GL_FLOAT, false, 4 * 4, quadVbo)
        quadVbo.position(2)
        GLES32.glEnableVertexAttribArray(uvLoc)
        GLES32.glVertexAttribPointer(uvLoc, 2, GLES32.GL_FLOAT, false, 4 * 4, quadVbo)
    }

    private fun unbindQuad(posLoc: Int, uvLoc: Int) {
        GLES32.glDisableVertexAttribArray(posLoc)
        GLES32.glDisableVertexAttribArray(uvLoc)
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES32.glCreateShader(type)
        GLES32.glShaderSource(shader, src)
        GLES32.glCompileShader(shader)
        val status = IntArray(1)
        GLES32.glGetShaderiv(shader, GLES32.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES32.glGetShaderInfoLog(shader)
            GLES32.glDeleteShader(shader)
            throw RuntimeException("Shader compile error: $log\n$src")
        }
        return shader
    }

    private fun buildProgram(vs: String, fs: String): Int {
        val v = compileShader(GLES32.GL_VERTEX_SHADER, vs)
        val f = compileShader(GLES32.GL_FRAGMENT_SHADER, fs)
        val p = GLES32.glCreateProgram()
        GLES32.glAttachShader(p, v)
        GLES32.glAttachShader(p, f)
        GLES32.glLinkProgram(p)
        val status = IntArray(1)
        GLES32.glGetProgramiv(p, GLES32.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES32.glGetProgramInfoLog(p)
            GLES32.glDeleteProgram(p)
            throw RuntimeException("Program link error: $log")
        }
        GLES32.glDeleteShader(v)
        GLES32.glDeleteShader(f)
        return p
    }

    companion object {
        const val HAND_STYLE_SKELETON = 0
        const val HAND_STYLE_QUEST = 1
        private const val MESH_SEGMENTS = 5
        private const val MESH_RADIAL = 7
        private val HAND_CONNECTIONS = intArrayOf(
            0,1, 1,2, 2,3, 3,4,       // thumb
            0,5, 5,6, 6,7, 7,8,       // index
            0,9, 9,10, 10,11, 11,12,  // middle
            0,13, 13,14, 14,15, 15,16,// ring
            0,17, 17,18, 18,19, 19,20,// pinky
            5,9, 9,13, 13,17          // palm
        )
        // Bone list for capsule mesh: wrist/index/middle/ring/pinky chains + palm bars.
        private val HAND_BONES = intArrayOf(
            0,1, 1,2, 2,3, 3,4,       // thumb
            0,5, 5,6, 6,7, 7,8,       // index
            0,9, 9,10, 10,11, 11,12,  // middle
            0,13, 13,14, 14,15, 15,16,// ring
            0,17, 17,18, 18,19, 19,20,// pinky
            5,9, 9,13, 13,17          // palm
        )

        // Passthrough shader with barrel distortion + chromatic aberration.
        private const val PASSTHROUGH_VS = """
            #version 320 es
            layout(location=0) in vec2 aPos;
            layout(location=1) in vec2 aUv;
            out vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        """

        private const val PASSTHROUGH_FS = """
            #version 320 es
            precision mediump float;
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTex;
            uniform float uK1;
            uniform float uK2;
            uniform float uCA;
            uniform float uEyeOffset;
            uniform float uStereoOffset;

            vec2 distort(vec2 uv, float k1, float k2) {
                vec2 cc = uv * 2.0 - 1.0;
                float r2 = dot(cc, cc);
                float f = 1.0 + k1 * r2 + k2 * r2 * r2;
                return (cc * f) * 0.5 + 0.5;
            }

            void main() {
                vec2 uv = vUv;
                // Apply stereo offset for faux depth.
                uv.x += uStereoOffset;
                // Slight vertical fit.
                uv.y = uv.y * 0.92 + 0.04;

                vec2 uvR = distort(uv, uK1 + uCA, uK2);
                vec2 uvG = distort(uv, uK1, uK2);
                vec2 uvB = distort(uv, uK1 - uCA, uK2);

                float r = texture(uTex, uvR).r;
                float g = texture(uTex, uvG).g;
                float b = texture(uTex, uvB).b;

                // Vignette for VR lens feel.
                vec2 cc = vUv * 2.0 - 1.0;
                float vig = 1.0 - dot(cc * 0.55, cc * 0.55);
                vig = clamp(vig, 0.0, 1.0);
                fragColor = vec4(vec3(r,g,b) * vig, 1.0);

                // Discard outside lens circle softly.
                float d = length(cc);
                float edge = smoothstep(1.05, 0.95, d);
                fragColor.rgb *= edge;
            }
        """

        private const val PANEL_VS = """
            #version 320 es
            layout(location=0) in vec3 aPos;
            layout(location=1) in vec2 aUv;
            uniform mat4 uMvp;
            out vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """

        private const val PANEL_FS = """
            #version 320 es
            precision mediump float;
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTex;
            uniform float uAlpha;
            void main() {
                vec4 c = texture(uTex, vUv);
                fragColor = vec4(c.rgb, c.a * uAlpha);
            }
        """

        private const val HAND_VS = """
            #version 320 es
            layout(location=0) in vec3 aPos;
            uniform mat4 uMvp;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
                gl_PointSize = 14.0;
            }
        """

        // Fresnel-like glow for hand points/lines.
        private const val HAND_FS = """
            #version 320 es
            precision mediump float;
            uniform vec4 uColor;
            uniform float uPinch;
            uniform float uAlpha;
            out vec4 fragColor;
            void main() {
                // Soft circular point sprite.
                vec2 p = gl_PointCoord * 2.0 - 1.0;
                float d = dot(p,p);
                float core = smoothstep(1.0, 0.0, d);
                float rim = smoothstep(1.0, 0.6, d) - smoothstep(0.6, 0.0, d);
                vec3 col = uColor.rgb + vec3(0.2, 0.4, 0.3) * uPinch * rim;
                fragColor = vec4(col, core * uAlpha);
            }
        """

        // Meta Quest-style hand mesh shader: translucent skin + Fresnel rim + pinch glow.
        private const val HAND_MESH_VS = """
            #version 320 es
            layout(location=0) in vec3 aPos;
            layout(location=1) in vec3 aNormal;
            layout(location=2) in vec2 aUv;
            uniform mat4 uMvp;
            out vec3 vNormal;
            out vec3 vWorldPos;
            out vec2 vUv;
            void main() {
                vNormal = aNormal;
                vWorldPos = aPos;
                vUv = aUv;
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """

        private const val HAND_MESH_FS = """
            #version 320 es
            precision mediump float;
            in vec3 vNormal;
            in vec3 vWorldPos;
            in vec2 vUv;
            uniform vec4 uColor;
            uniform float uAlpha;
            uniform float uPinch;
            out vec4 fragColor;
            void main() {
                vec3 N = normalize(vNormal);
                vec3 V = normalize(vec3(0.0, 0.0, 1.0) - vWorldPos);
                float fres = pow(1.0 - max(dot(N, V), 0.0), 2.2);
                float core = 0.10 + 0.18 * max(dot(N, vec3(0.2,0.6,0.8)), 0.0);
                vec3 col = uColor.rgb * (core + fres * 0.9);
                col += vec3(0.15, 0.55, 0.35) * uPinch * fres;
                float a = clamp(uAlpha * (0.35 + fres * 0.65 + core), 0.0, 1.0);
                fragColor = vec4(col, a);
            }
        """

        private const val GRID_VS = """
            #version 320 es
            layout(location=0) in vec3 aPos;
            uniform mat4 uMvp;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """

        private const val GRID_FS = """
            #version 320 es
            precision mediump float;
            uniform vec4 uColor;
            out vec4 fragColor;
            void main() {
                fragColor = uColor;
            }
        """

        private const val RAY_VS = """
            #version 320 es
            layout(location=0) in vec3 aPos;
            uniform mat4 uMvp;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """

        private const val RAY_FS = """
            #version 320 es
            precision mediump float;
            uniform vec4 uColor;
            out vec4 fragColor;
            void main() {
                fragColor = uColor;
            }
        """
    }
}
