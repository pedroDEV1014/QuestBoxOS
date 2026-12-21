#pragma once

#include "one_euro_filter.h"
#include "kalman_filter.h"
#include <cstdint>
#include <algorithm>
#include <cmath>

namespace qbx {

constexpr int kLandmarksPerHand = 21;
constexpr int kMaxHands = 2;

enum GestureFlags : uint32_t {
    GESTURE_NONE        = 0,
    GESTURE_PINCH       = 1 << 0,
    GESTURE_PINCH_DOWN  = 1 << 1, // rising edge
    GESTURE_PINCH_UP    = 1 << 2, // falling edge
    GESTURE_DRAG        = 1 << 3,
    GESTURE_PALM_MENU   = 1 << 4,
    GESTURE_FIST        = 1 << 5,
    GESTURE_FIST_SCROLL = 1 << 6,
    GESTURE_RECENTER_HOLD = 1 << 7,
};

struct HandConfig {
    float minCutoff = 1.2f;
    float beta = 0.018f;
    float dCutoff = 1.0f;
    float pinchStart = 0.028f;
    float pinchEnd = 0.038f;
    float fistCurlThreshold = 0.62f;
    float palmMenuHoldMs = 400.0f;
    float recenterHoldMs = 2000.0f;
    float occlusionGraceMs = 300.0f;
};

struct HandOutput {
    bool tracked = false;
    bool isRight = true;
    float confidence = 0.0f;
    float landmarks[ kLandmarksPerHand * 3 ]; // x,y,z in normalized camera space (0..1, z negative forward in MP)
    float worldLandmarks[ kLandmarksPerHand * 3 ]; // smoothed/predicted, ready for rendering
    float palmNormal[3] = {0,0,-1};
    float palmCenter[3] = {0,0,0};
    float rayOrigin[3] = {0,0,0};
    float rayDir[3] = {0,0,-1};
    float pinchStrength = 0.0f; // 0=open, 1=pinched
    uint32_t gestures = GESTURE_NONE;
    float scrollDeltaY = 0.0f;
    float ageMs = 0.0f; // time since last real detection
    float velocity[3] = {0,0,0};
};

struct TrackerState {
    bool everSeen = false;
    bool tracked = false;
    bool isRight = true;
    float confidence = 0.0f;
    uint64_t lastSeenMs = 0;
    uint64_t lastUpdateMs = 0;

    OneEuroFilter3D euro[kLandmarksPerHand];
    KalmanFilter3D kalman[kLandmarksPerHand];

    Vec3 smoothed[kLandmarksPerHand];
    Vec3 predicted[kLandmarksPerHand];
    Vec3 lastSmoothed[kLandmarksPerHand];
    Vec3 velocityAvg{0,0,0};

    bool pinched = false;
    bool pinchLatched = false;
    uint64_t palmMenuStartMs = 0;
    bool palmMenuFired = false;
    uint64_t fistStartMs = 0;
    bool recenterFired = false;
    float lastFistY = 0.0f;
    bool fistScrolling = false;
};

class HybridHandTracker {
public:
    void configure(const HandConfig& cfg) {
        cfg_ = cfg;
        for (int h = 0; h < kMaxHands; ++h) {
            for (int i = 0; i < kLandmarksPerHand; ++i) {
                hands_[h].euro[i].configure(cfg_.minCutoff, cfg_.beta, cfg_.dCutoff);
                hands_[h].kalman[i].configure(0.0005f, 0.02f, 0.0025f);
            }
        }
    }

    void reset() {
        for (int h = 0; h < kMaxHands; ++h) hands_[h] = TrackerState{};
    }

    // Called from ML thread when MediaPipe produces landmarks.
    // landmarks: 21 * 3 floats (x,y,z) normalized.
    void onLandmarks(int handIndex, bool isRight, float confidence,
                     const float* landmarks, int landmarkCount, uint64_t timestampMs);

    // Called from render/prediction tick to advance prediction (can be higher rate than ML).
    void predict(int handIndex, uint64_t nowMs);

    // Fill output for rendering/UI.
    void getOutput(int handIndex, uint64_t nowMs, HandOutput& out) const;

    const HandConfig& config() const { return cfg_; }

private:
    void detectGestures(int handIndex, uint64_t nowMs);
    static float dist3(const Vec3& a, const Vec3& b);
    static Vec3 sub(const Vec3& a, const Vec3& b);
    static Vec3 add(const Vec3& a, const Vec3& b);
    static Vec3 mul(const Vec3& a, float s);
    static float dot(const Vec3& a, const Vec3& b);
    static Vec3 cross(const Vec3& a, const Vec3& b);
    static Vec3 normalize(const Vec3& v);
    static float length(const Vec3& v);

    HandConfig cfg_;
    TrackerState hands_[kMaxHands];
};

} // namespace qbx
