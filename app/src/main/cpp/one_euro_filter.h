#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>

namespace qbx {

inline float alpha(float cutoff, float dt) {
    const float tau = 1.0f / (2.0f * 3.14159265358979323846f * cutoff);
    return 1.0f / (1.0f + tau / std::max(dt, 1e-6f));
}

/**
 * One Euro Filter for 1D signals.
 * Low jitter when slow, low latency when fast.
 * Ref: Casiez et al., 2012.
 */
class OneEuroFilter1D {
public:
    OneEuroFilter1D() = default;

    void configure(float minCutoff, float beta, float dCutoff) {
        minCutoff_ = minCutoff;
        beta_ = beta;
        dCutoff_ = dCutoff;
    }

    void reset(float value) {
        xPrev_ = value;
        dxPrev_ = 0.0f;
        initialized_ = true;
    }

    bool initialized() const { return initialized_; }

    float filter(float x, float dt) {
        if (!initialized_ || dt <= 0.0f) {
            reset(x);
            return x;
        }
        const float dx = (x - xPrev_) / dt;
        const float aD = alpha(dCutoff_, dt);
        const float dxHat = dxPrev_ + aD * (dx - dxPrev_);

        const float cutoff = minCutoff_ + beta_ * std::fabs(dxHat);
        const float a = alpha(cutoff, dt);
        const float xHat = xPrev_ + a * (x - xPrev_);

        xPrev_ = xHat;
        dxPrev_ = dxHat;
        return xHat;
    }

private:
    float minCutoff_ = 1.2f;
    float beta_ = 0.018f;
    float dCutoff_ = 1.0f;
    float xPrev_ = 0.0f;
    float dxPrev_ = 0.0f;
    bool initialized_ = false;
};

struct Vec3 {
    float x = 0.f, y = 0.f, z = 0.f;
};

class OneEuroFilter3D {
public:
    void configure(float minCutoff, float beta, float dCutoff) {
        fx_.configure(minCutoff, beta, dCutoff);
        fy_.configure(minCutoff, beta, dCutoff);
        fz_.configure(minCutoff, beta, dCutoff);
    }

    void reset(const Vec3& v) {
        fx_.reset(v.x);
        fy_.reset(v.y);
        fz_.reset(v.z);
    }

    bool initialized() const { return fx_.initialized(); }

    Vec3 filter(const Vec3& v, float dt) {
        return {fx_.filter(v.x, dt), fy_.filter(v.y, dt), fz_.filter(v.z, dt)};
    }

private:
    OneEuroFilter1D fx_;
    OneEuroFilter1D fy_;
    OneEuroFilter1D fz_;
};

} // namespace qbx
