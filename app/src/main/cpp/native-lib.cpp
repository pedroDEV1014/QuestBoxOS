#include <jni.h>
#include <android/log.h>
#include <mutex>
#include <cstring>
#include <algorithm>
#include <cmath>

#include "hand_tracker_native.h"

#define LOG_TAG "QuestBoxNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace qbx {

static float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

float HybridHandTracker::dist3(const Vec3& a, const Vec3& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return std::sqrt(dx*dx + dy*dy + dz*dz);
}
Vec3 HybridHandTracker::sub(const Vec3& a, const Vec3& b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Vec3 HybridHandTracker::add(const Vec3& a, const Vec3& b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
Vec3 HybridHandTracker::mul(const Vec3& a, float s) { return {a.x*s, a.y*s, a.z*s}; }
float HybridHandTracker::dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec3 HybridHandTracker::cross(const Vec3& a, const Vec3& b) {
    return {
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    };
}
float HybridHandTracker::length(const Vec3& v) { return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z); }
Vec3 HybridHandTracker::normalize(const Vec3& v) {
    float l = length(v);
    if (l < 1e-6f) return {0,0,-1};
    return {v.x/l, v.y/l, v.z/l};
}

void HybridHandTracker::onLandmarks(int handIndex, bool isRight, float confidence,
                                    const float* landmarks, int landmarkCount, uint64_t timestampMs) {
    if (handIndex < 0 || handIndex >= kMaxHands) return;
    if (landmarkCount < kLandmarksPerHand) return;
    TrackerState& st = hands_[handIndex];
    st.isRight = isRight;
    st.confidence = confidence;
    st.tracked = true;
    st.everSeen = true;
    st.lastSeenMs = timestampMs;

    // Compute dt based on last real ML update (not prediction tick) for filter stability.
    float dt = 0.033f;
    if (st.lastUpdateMs != 0 && timestampMs > st.lastUpdateMs) {
        dt = (float)(timestampMs - st.lastUpdateMs) / 1000.0f;
        dt = clampf(dt, 0.005f, 0.2f);
    }
    st.lastUpdateMs = timestampMs;

    for (int i = 0; i < kLandmarksPerHand; ++i) {
        Vec3 m{landmarks[i*3 + 0], landmarks[i*3 + 1], landmarks[i*3 + 2]};
        // One Euro smooths the measurement.
        if (!st.euro[i].initialized()) st.euro[i].reset(m);
        Vec3 sm = st.euro[i].filter(m, dt);
        st.smoothed[i] = sm;
        // Kalman takes the smoothed point as measurement to reduce jitter in velocity estimation.
        if (!st.kalman[i].initialized()) st.kalman[i].initialize(sm);
        st.kalman[i].predict(dt);
        st.kalman[i].update(sm);
        st.predicted[i] = st.kalman[i].position();
        st.lastSmoothed[i] = sm;
    }

    // Average velocity over wrist/index/middle MCP for gesture inertia.
    const int ids[4] = {0, 5, 9, 13};
    Vec3 v{0,0,0};
    for (int k = 0; k < 4; ++k) {
        Vec3 kv = st.kalman[ids[k]].velocity();
        v.x += kv.x; v.y += kv.y; v.z += kv.z;
    }
    st.velocityAvg = {v.x/4.f, v.y/4.f, v.z/4.f};

    detectGestures(handIndex, timestampMs);
}

void HybridHandTracker::predict(int handIndex, uint64_t nowMs) {
    if (handIndex < 0 || handIndex >= kMaxHands) return;
    TrackerState& st = hands_[handIndex];
    if (!st.everSeen) return;

    const uint64_t age = (nowMs > st.lastSeenMs) ? (nowMs - st.lastSeenMs) : 0;
    st.tracked = age <= (uint64_t)cfg_.occlusionGraceMs;

    // Predict forward from last ML sample. This keeps motion at render rate.
    float dtAhead = (float)age / 1000.0f;
    dtAhead = clampf(dtAhead, 0.0f, 0.35f);

    for (int i = 0; i < kLandmarksPerHand; ++i) {
        if (st.kalman[i].initialized()) {
            // Use Kalman prediction (constant velocity) for short gaps / frame extrapolation.
            st.predicted[i] = st.kalman[i].predicted(dtAhead);
        } else {
            st.predicted[i] = st.smoothed[i];
        }
    }

    // During occlusion keep gesture state stable but don't emit rising edges.
    if (!st.tracked) {
        st.palmMenuFired = false;
        st.recenterFired = false;
        st.fistScrolling = false;
    }
}

void HybridHandTracker::detectGestures(int handIndex, uint64_t nowMs) {
    TrackerState& st = hands_[handIndex];
    if (!st.everSeen) return;

    const Vec3 thumbTip = st.predicted[4];
    const Vec3 indexTip = st.predicted[8];
    const Vec3 middleTip = st.predicted[12];
    const Vec3 ringTip = st.predicted[16];
    const Vec3 pinkyTip = st.predicted[20];
    const Vec3 wrist = st.predicted[0];
    const Vec3 indexMcp = st.predicted[5];
    const Vec3 middleMcp = st.predicted[9];
    const Vec3 ringMcp = st.predicted[13];
    const Vec3 pinkyMcp = st.predicted[17];

    // Pinch with hysteresis.
    const float pinchDist = dist3(thumbTip, indexTip);
    const bool wasPinched = st.pinched;
    if (!st.pinched && pinchDist < cfg_.pinchStart) {
        st.pinched = true;
    } else if (st.pinched && pinchDist > cfg_.pinchEnd) {
        st.pinched = false;
    }

    // Fist detection: average fingertip-to-wrist distance relative to MCP-to-wrist.
    auto fingerCurl = [&](const Vec3& tip, const Vec3& mcp) -> float {
        const float tipD = dist3(tip, wrist);
        const float mcpD = dist3(mcp, wrist);
        if (mcpD < 1e-5f) return 0.0f;
        // 0 = extended, 1 = curled
        return clampf(1.0f - (tipD / (mcpD * 1.8f)), 0.0f, 1.0f);
    };
    const float curlIndex = fingerCurl(indexTip, indexMcp);
    const float curlMiddle = fingerCurl(middleTip, middleMcp);
    const float curlRing = fingerCurl(ringTip, ringMcp);
    const float curlPinky = fingerCurl(pinkyTip, pinkyMcp);
    const float avgCurl = (curlIndex + curlMiddle + curlRing + curlPinky) * 0.25f;
    const bool fist = avgCurl > cfg_.fistCurlThreshold;

    // Palm menu: palm facing camera/user, fingers extended (not fist), hand relatively stable.
    // Palm normal from wrist->indexMcp x wrist->pinkyMcp.
    const Vec3 vA = sub(indexMcp, wrist);
    const Vec3 vB = sub(pinkyMcp, wrist);
    Vec3 palmNormal = normalize(cross(vA, vB));
    // MediaPipe z points toward camera in image space differently per handedness; use heuristic.
    // We consider palm facing when normal.z is strongly negative (towards camera) and not fist.
    const bool fingersExtended = avgCurl < 0.45f;
    const bool palmFacing = std::fabs(palmNormal.z) > 0.55f && palmNormal.z < 0.0f;
    const bool palmMenuPose = palmFacing && fingersExtended && !st.pinched;

    if (palmMenuPose) {
        if (st.palmMenuStartMs == 0) st.palmMenuStartMs = nowMs;
    } else {
        st.palmMenuStartMs = 0;
        st.palmMenuFired = false;
    }

    // Fist hold for recenter and fist scroll.
    if (fist) {
        if (st.fistStartMs == 0) {
            st.fistStartMs = nowMs;
            st.lastFistY = wrist.y;
            st.fistScrolling = false;
        }
    } else {
        st.fistStartMs = 0;
        st.recenterFired = false;
        st.fistScrolling = false;
    }

    // Scroll delta while fist is held and moving vertically.
    if (fist && st.fistStartMs != 0) {
        const float dy = wrist.y - st.lastFistY;
        // Small deadzone to avoid jitter scroll.
        if (std::fabs(dy) > 0.003f) {
            st.fistScrolling = true;
            st.lastFistY = wrist.y;
        }
    }

    (void)wasPinched; // edges computed in getOutput via flags logic below by storing previous? simpler: compute in getOutput.
}

void HybridHandTracker::getOutput(int handIndex, uint64_t nowMs, HandOutput& out) const {
    out = HandOutput{};
    if (handIndex < 0 || handIndex >= kMaxHands) return;
    const TrackerState& st = hands_[handIndex];
    out.tracked = st.tracked;
    out.isRight = st.isRight;
    out.confidence = st.confidence;
    out.ageMs = st.lastSeenMs == 0 ? 9999.0f : (float)((nowMs > st.lastSeenMs) ? (nowMs - st.lastSeenMs) : 0);
    out.velocity[0] = st.velocityAvg.x;
    out.velocity[1] = st.velocityAvg.y;
    out.velocity[2] = st.velocityAvg.z;

    if (!st.everSeen) return;

    for (int i = 0; i < kLandmarksPerHand; ++i) {
        out.landmarks[i*3 + 0] = st.smoothed[i].x;
        out.landmarks[i*3 + 1] = st.smoothed[i].y;
        out.landmarks[i*3 + 2] = st.smoothed[i].z;
        out.worldLandmarks[i*3 + 0] = st.predicted[i].x;
        out.worldLandmarks[i*3 + 1] = st.predicted[i].y;
        out.worldLandmarks[i*3 + 2] = st.predicted[i].z;
    }

    const Vec3 wrist = st.predicted[0];
    const Vec3 indexMcp = st.predicted[5];
    const Vec3 pinkyMcp = st.predicted[17];
    const Vec3 indexTip = st.predicted[8];
    const Vec3 thumbTip = st.predicted[4];
    const Vec3 middleMcp = st.predicted[9];

    out.palmCenter[0] = (wrist.x + indexMcp.x + middleMcp.x + pinkyMcp.x) * 0.25f;
    out.palmCenter[1] = (wrist.y + indexMcp.y + middleMcp.y + pinkyMcp.y) * 0.25f;
    out.palmCenter[2] = (wrist.z + indexMcp.z + middleMcp.z + pinkyMcp.z) * 0.25f;

    const Vec3 vA = sub(indexMcp, wrist);
    const Vec3 vB = sub(pinkyMcp, wrist);
    const Vec3 n = normalize(cross(vA, vB));
    out.palmNormal[0] = n.x; out.palmNormal[1] = n.y; out.palmNormal[2] = n.z;

    // Ray origin near index MCP / palm base, direction from wrist toward index MCP then forward.
    const Vec3 rayOrigin = add(indexMcp, mul(sub(indexMcp, wrist), 0.15f));
    // Blend between "pointing" direction (indexMcp->indexTip) and palm forward for stability.
    Vec3 pointDir = normalize(sub(indexTip, indexMcp));
    Vec3 forward = normalize(sub(indexMcp, wrist));
    // Prefer pointing direction; fall back to forward.
    Vec3 rayDir = normalize(add(mul(pointDir, 0.75f), mul(forward, 0.25f)));
    out.rayOrigin[0] = rayOrigin.x; out.rayOrigin[1] = rayOrigin.y; out.rayOrigin[2] = rayOrigin.z;
    out.rayDir[0] = rayDir.x; out.rayDir[1] = rayDir.y; out.rayDir[2] = rayDir.z;

    // Pinch strength for visual feedback.
    const float pinchDist = dist3(thumbTip, indexTip);
    const float pinchStrength = 1.0f - clampf((pinchDist - cfg_.pinchStart) / (cfg_.pinchEnd - cfg_.pinchStart + 0.0001f), 0.0f, 1.0f);
    out.pinchStrength = clampf(pinchStrength, 0.0f, 1.0f);

    uint32_t gestures = GESTURE_NONE;
    // Recompute pinch state deterministically from predicted landmarks (stateless for output).
    const bool pinched = pinchDist < ((cfg_.pinchStart + cfg_.pinchEnd) * 0.5f);
    if (pinched) gestures |= GESTURE_PINCH;

    // Fist / curl.
    auto fingerCurl = [&](const Vec3& tip, const Vec3& mcp) -> float {
        const float tipD = dist3(tip, wrist);
        const float mcpD = dist3(mcp, wrist);
        if (mcpD < 1e-5f) return 0.0f;
        return clampf(1.0f - (tipD / (mcpD * 1.8f)), 0.0f, 1.0f);
    };
    const float curlIndex = fingerCurl(st.predicted[8], st.predicted[5]);
    const float curlMiddle = fingerCurl(st.predicted[12], st.predicted[9]);
    const float curlRing = fingerCurl(st.predicted[16], st.predicted[13]);
    const float curlPinky = fingerCurl(st.predicted[20], st.predicted[17]);
    const float avgCurl = (curlIndex + curlMiddle + curlRing + curlPinky) * 0.25f;
    const bool fist = avgCurl > cfg_.fistCurlThreshold;
    if (fist) gestures |= GESTURE_FIST;

    // Palm menu pose.
    const bool fingersExtended = avgCurl < 0.45f;
    const bool palmFacing = std::fabs(n.z) > 0.55f && n.z < 0.0f;
    const bool palmMenuPose = palmFacing && fingersExtended && !pinched;
    if (palmMenuPose && st.palmMenuStartMs != 0 && (nowMs - st.palmMenuStartMs) >= (uint64_t)cfg_.palmMenuHoldMs) {
        gestures |= GESTURE_PALM_MENU;
    }

    // Fist scroll / recenter hold.
    if (fist && st.fistStartMs != 0) {
        const uint64_t held = nowMs - st.fistStartMs;
        if (held >= (uint64_t)cfg_.recenterHoldMs) {
            gestures |= GESTURE_RECENTER_HOLD;
        } else if (held > 150) {
            // expose scroll delta via velocity in Y (render side can integrate)
            gestures |= GESTURE_FIST_SCROLL;
        }
    }

    out.gestures = gestures;
    // Scroll delta: use wrist vertical velocity projected to a per-frame delta hint.
    out.scrollDeltaY = st.velocityAvg.y;
}

} // namespace qbx

// -------------------- JNI bridge --------------------

using qbx::HybridHandTracker;
using qbx::HandConfig;
using qbx::HandOutput;
using qbx::kLandmarksPerHand;
using qbx::kMaxHands;

static std::mutex gMutex;
static HybridHandTracker gTracker;
static bool gConfigured = false;

extern "C" {

JNIEXPORT void JNICALL
Java_com_questboxos_tracking_NativeBridge_nativeInit(JNIEnv*, jclass,
    jfloat minCutoff, jfloat beta, jfloat dCutoff,
    jfloat pinchStart, jfloat pinchEnd,
    jfloat fistCurlThreshold,
    jfloat palmMenuHoldMs, jfloat recenterHoldMs, jfloat occlusionGraceMs) {
    std::lock_guard<std::mutex> lock(gMutex);
    HandConfig cfg;
    cfg.minCutoff = minCutoff;
    cfg.beta = beta;
    cfg.dCutoff = dCutoff;
    cfg.pinchStart = pinchStart;
    cfg.pinchEnd = pinchEnd;
    cfg.fistCurlThreshold = fistCurlThreshold;
    cfg.palmMenuHoldMs = palmMenuHoldMs;
    cfg.recenterHoldMs = recenterHoldMs;
    cfg.occlusionGraceMs = occlusionGraceMs;
    gTracker.configure(cfg);
    gTracker.reset();
    gConfigured = true;
    LOGI("Native hand tracker initialized");
}

JNIEXPORT void JNICALL
Java_com_questboxos_tracking_NativeBridge_nativeReset(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(gMutex);
    gTracker.reset();
}

JNIEXPORT void JNICALL
Java_com_questboxos_tracking_NativeBridge_nativeOnLandmarks(
    JNIEnv* env, jclass,
    jint handIndex, jboolean isRight, jfloat confidence,
    jfloatArray landmarks, jlong timestampMs) {
    if (!landmarks) return;
    const jsize len = env->GetArrayLength(landmarks);
    if (len < kLandmarksPerHand * 3) return;

    jfloat buf[kLandmarksPerHand * 3];
    env->GetFloatArrayRegion(landmarks, 0, kLandmarksPerHand * 3, buf);

    std::lock_guard<std::mutex> lock(gMutex);
    if (!gConfigured) {
        gTracker.configure(HandConfig{});
        gConfigured = true;
    }
    gTracker.onLandmarks((int)handIndex, isRight == JNI_TRUE, (float)confidence,
                         buf, kLandmarksPerHand, (uint64_t)timestampMs);
}

JNIEXPORT void JNICALL
Java_com_questboxos_tracking_NativeBridge_nativePredict(JNIEnv*, jclass, jlong nowMs) {
    std::lock_guard<std::mutex> lock(gMutex);
    if (!gConfigured) return;
    for (int h = 0; h < kMaxHands; ++h) {
        gTracker.predict(h, (uint64_t)nowMs);
    }
}

// Returns a packed float array for one hand.
// Layout (floats):
// [0] tracked (0/1)
// [1] isRight (0/1)
// [2] confidence
// [3] pinchStrength
// [4] gestures bits (as float)
// [5] ageMs
// [6..8] palmCenter
// [9..11] palmNormal
// [12..14] rayOrigin
// [15..17] rayDir
// [18..20] velocity
// [21..20+63] worldLandmarks (21*3)
// Total = 21 + 63 = 84 floats
JNIEXPORT jfloatArray JNICALL
Java_com_questboxos_tracking_NativeBridge_nativeGetHand(JNIEnv* env, jclass, jint handIndex, jlong nowMs) {
    HandOutput out;
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (!gConfigured) {
            gTracker.configure(HandConfig{});
            gConfigured = true;
        }
        // Ensure prediction is up-to-date for this query.
        gTracker.predict((int)handIndex, (uint64_t)nowMs);
        gTracker.getOutput((int)handIndex, (uint64_t)nowMs, out);
    }

    const int kHeader = 21;
    const int kTotal = kHeader + kLandmarksPerHand * 3;
    jfloatArray arr = env->NewFloatArray(kTotal);
    if (!arr) return nullptr;

    jfloat buf[kTotal];
    buf[0] = out.tracked ? 1.0f : 0.0f;
    buf[1] = out.isRight ? 1.0f : 0.0f;
    buf[2] = out.confidence;
    buf[3] = out.pinchStrength;
    buf[4] = (float)out.gestures;
    buf[5] = out.ageMs;
    buf[6] = out.palmCenter[0]; buf[7] = out.palmCenter[1]; buf[8] = out.palmCenter[2];
    buf[9] = out.palmNormal[0]; buf[10] = out.palmNormal[1]; buf[11] = out.palmNormal[2];
    buf[12] = out.rayOrigin[0]; buf[13] = out.rayOrigin[1]; buf[14] = out.rayOrigin[2];
    buf[15] = out.rayDir[0]; buf[16] = out.rayDir[1]; buf[17] = out.rayDir[2];
    buf[18] = out.velocity[0]; buf[19] = out.velocity[1]; buf[20] = out.velocity[2];
    for (int i = 0; i < kLandmarksPerHand * 3; ++i) {
        buf[kHeader + i] = out.worldLandmarks[i];
    }
    env->SetFloatArrayRegion(arr, 0, kTotal, buf);
    return arr;
}

} // extern "C"
