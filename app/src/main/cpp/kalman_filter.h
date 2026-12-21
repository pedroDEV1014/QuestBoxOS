#pragma once

#include "one_euro_filter.h"
#include <algorithm>

namespace qbx {

/**
 * Simple constant-velocity Kalman filter for 3D position.
 * Used to predict hand position between ML frames and during short occlusions.
 *
 * State: [x, y, z, vx, vy, vz]
 * Measurement: [x, y, z]
 */
class KalmanFilter3D {
public:
    KalmanFilter3D() { reset(); }

    void reset() {
        initialized_ = false;
        for (int i = 0; i < 6; ++i) {
            x_[i] = 0.0f;
            for (int j = 0; j < 6; ++j) P_[i][j] = (i == j) ? 1.0f : 0.0f;
        }
        // Higher initial velocity uncertainty.
        P_[3][3] = P_[4][4] = P_[5][5] = 10.0f;
    }

    void configure(float processNoisePos, float processNoiseVel, float measurementNoise) {
        qPos_ = processNoisePos;
        qVel_ = processNoiseVel;
        rMeas_ = measurementNoise;
    }

    void initialize(const Vec3& pos) {
        x_[0] = pos.x; x_[1] = pos.y; x_[2] = pos.z;
        x_[3] = 0.f; x_[4] = 0.f; x_[5] = 0.f;
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) P_[i][j] = (i == j) ? 0.5f : 0.0f;
        P_[3][3] = P_[4][4] = P_[5][5] = 5.0f;
        initialized_ = true;
    }

    bool initialized() const { return initialized_; }

    void predict(float dt) {
        if (!initialized_) return;
        dt = std::clamp(dt, 0.001f, 0.1f);

        // State transition: pos += vel * dt
        x_[0] += x_[3] * dt;
        x_[1] += x_[4] * dt;
        x_[2] += x_[5] * dt;

        // P = F P F^T + Q
        // F is identity with dt on velocity->position entries.
        // Update covariance analytically for this simple structure.
        // P00 += dt*P30 + dt*(P03 + dt*P33) + qPos etc.
        float P00 = P_[0][0], P01 = P_[0][1], P02 = P_[0][2], P03 = P_[0][3], P04 = P_[0][4], P05 = P_[0][5];
        float P10 = P_[1][0], P11 = P_[1][1], P12 = P_[1][2], P13 = P_[1][3], P14 = P_[1][4], P15 = P_[1][5];
        float P20 = P_[2][0], P21 = P_[2][1], P22 = P_[2][2], P23 = P_[2][3], P24 = P_[2][4], P25 = P_[2][5];
        float P30 = P_[3][0], P31 = P_[3][1], P32 = P_[3][2], P33 = P_[3][3], P34 = P_[3][4], P35 = P_[3][5];
        float P40 = P_[4][0], P41 = P_[4][1], P42 = P_[4][2], P43 = P_[4][3], P44 = P_[4][4], P45 = P_[4][5];
        float P50 = P_[5][0], P51 = P_[5][1], P52 = P_[5][2], P53 = P_[5][3], P54 = P_[5][4], P55 = P_[5][5];

        // New P after F*P*F^T
        P_[0][0] = P00 + dt*(P30 + P03) + dt*dt*P33 + qPos_;
        P_[0][1] = P01 + dt*(P31 + P04) + dt*dt*P34;
        P_[0][2] = P02 + dt*(P32 + P05) + dt*dt*P35;
        P_[0][3] = P03 + dt*P33;
        P_[0][4] = P04 + dt*P34;
        P_[0][5] = P05 + dt*P35;

        P_[1][0] = P10 + dt*(P40 + P13) + dt*dt*P43;
        P_[1][1] = P11 + dt*(P41 + P14) + dt*dt*P44 + qPos_;
        P_[1][2] = P12 + dt*(P42 + P15) + dt*dt*P45;
        P_[1][3] = P13 + dt*P43;
        P_[1][4] = P14 + dt*P44;
        P_[1][5] = P15 + dt*P45;

        P_[2][0] = P20 + dt*(P50 + P23) + dt*dt*P53;
        P_[2][1] = P21 + dt*(P51 + P24) + dt*dt*P54;
        P_[2][2] = P22 + dt*(P52 + P25) + dt*dt*P55 + qPos_;
        P_[2][3] = P23 + dt*P53;
        P_[2][4] = P24 + dt*P54;
        P_[2][5] = P25 + dt*P55;

        P_[3][0] = P30 + dt*P33;
        P_[3][1] = P31 + dt*P34;
        P_[3][2] = P32 + dt*P35;
        P_[3][3] = P33 + qVel_;
        P_[3][4] = P34;
        P_[3][5] = P35;

        P_[4][0] = P40 + dt*P43;
        P_[4][1] = P41 + dt*P44;
        P_[4][2] = P42 + dt*P45;
        P_[4][3] = P43;
        P_[4][4] = P44 + qVel_;
        P_[4][5] = P45;

        P_[5][0] = P50 + dt*P53;
        P_[5][1] = P51 + dt*P54;
        P_[5][2] = P52 + dt*P55;
        P_[5][3] = P53;
        P_[5][4] = P54;
        P_[5][5] = P55 + qVel_;
    }

    void update(const Vec3& meas) {
        if (!initialized_) { initialize(meas); return; }
        // Innovation
        const float y0 = meas.x - x_[0];
        const float y1 = meas.y - x_[1];
        const float y2 = meas.z - x_[2];

        // S = H P H^T + R, H selects position
        const float S00 = P_[0][0] + rMeas_;
        const float S01 = P_[0][1];
        const float S02 = P_[0][2];
        const float S10 = P_[1][0];
        const float S11 = P_[1][1] + rMeas_;
        const float S12 = P_[1][2];
        const float S20 = P_[2][0];
        const float S21 = P_[2][1];
        const float S22 = P_[2][2] + rMeas_;

        // Invert S (3x3)
        const float det =
            S00*(S11*S22 - S12*S21) -
            S01*(S10*S22 - S12*S20) +
            S02*(S10*S21 - S11*S20);
        if (std::fabs(det) < 1e-9f) return;
        const float invDet = 1.0f / det;
        float invS[3][3];
        invS[0][0] =  (S11*S22 - S12*S21) * invDet;
        invS[0][1] = -(S01*S22 - S02*S21) * invDet;
        invS[0][2] =  (S01*S12 - S02*S11) * invDet;
        invS[1][0] = -(S10*S22 - S12*S20) * invDet;
        invS[1][1] =  (S00*S22 - S02*S20) * invDet;
        invS[1][2] = -(S00*S12 - S02*S10) * invDet;
        invS[2][0] =  (S10*S21 - S11*S20) * invDet;
        invS[2][1] = -(S00*S21 - S01*S20) * invDet;
        invS[2][2] =  (S00*S11 - S01*S10) * invDet;

        // K = P * H^T * invS  (6x3)
        float K[6][3];
        for (int i = 0; i < 6; ++i) {
            K[i][0] = P_[i][0]*invS[0][0] + P_[i][1]*invS[1][0] + P_[i][2]*invS[2][0];
            K[i][1] = P_[i][0]*invS[0][1] + P_[i][1]*invS[1][1] + P_[i][2]*invS[2][1];
            K[i][2] = P_[i][0]*invS[0][2] + P_[i][1]*invS[1][2] + P_[i][2]*invS[2][2];
        }

        // x = x + K*y
        for (int i = 0; i < 6; ++i) {
            x_[i] += K[i][0]*y0 + K[i][1]*y1 + K[i][2]*y2;
        }

        // P = (I - K*H) * P
        float newP[6][6];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                newP[i][j] = P_[i][j]
                    - K[i][0]*P_[0][j]
                    - K[i][1]*P_[1][j]
                    - K[i][2]*P_[2][j];
            }
        }
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) P_[i][j] = newP[i][j];
    }

    Vec3 position() const { return {x_[0], x_[1], x_[2]}; }
    Vec3 velocity() const { return {x_[3], x_[4], x_[5]}; }

    Vec3 predicted(float dtAhead) const {
        if (!initialized_) return {0,0,0};
        return {
            x_[0] + x_[3] * dtAhead,
            x_[1] + x_[4] * dtAhead,
            x_[2] + x_[5] * dtAhead
        };
    }

private:
    float x_[6]{};
    float P_[6][6]{};
    float qPos_ = 0.0005f;
    float qVel_ = 0.01f;
    float rMeas_ = 0.0025f;
    bool initialized_ = false;
};

} // namespace qbx
