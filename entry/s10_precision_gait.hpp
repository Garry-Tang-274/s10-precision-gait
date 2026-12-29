// S10 slow rolling and diagonal stepping. Fixed storage, no clock / OS calls.
// SDK 6032068: input obs[57], output policy order [12 leg joints, 4 wheels].
// All angles in rad, lengths in m. One instance per policy runner, 50 Hz.
#pragma once
#include <math.h>

namespace s10_precision {
class Gait {
    static constexpr double pi = 3.14159265358979323846;
    static constexpr double dt = 0.02;
    static constexpr double cycle = 0.32;
    static constexpr double swing = 0.435; // double support between diagonals
    static constexpr double hip_x = 0.2277, hip_y = 0.0574;
    static constexpr double leg = 0.18, radius = 0.081;
    static constexpr double lateral = 0.0779 + 0.045891;
    static constexpr double rim = 0.0185;
    static constexpr double knee_load = 18.987425 * 9.81 / 4;
    static constexpr double stand_w = 0.181, stand_h = 0.426;
    static constexpr double walk_w = 0.094, walk_h = 0.428;
    static constexpr double center = 0.032; // payload-free MJCF has positive y COM
    static constexpr double transfer_delay = .08, transfer_duration = 0.8;
    static constexpr double transfer_lead = 0.465;
    struct Point {
        double x, y;
    };
    struct Ref {
        double hip, half, lever, weight, y;
    };

    double share_ = 0, gait_ = 0, phase_ = 0, moving_ = 0;
    double forward_ = 0, lateral_ = 0, angular_ = 0, omega_ = 0;
    double vx_i_ = 0, vy_i_ = 0, vy_est_ = 0, com_ = 0;
    double last_yaw_ = 0, target_ = 0, last_turn_ = 0;
    bool seen_ = false, started_ = false, opening_ = false, releasing_ = false;
    double last_angle_ = 0., rate_ = 0., vx_step_ = 0., yaw_offset_ = 0.;
    bool aborting_ = false;
    double stall_time_ = 0., stalled_direction_ = 0.;
    double last_knee_[4]{}, knee_sum_ = 0., support_ = 0.;
    int samples_ = 0;
    Point last_[4]{};
    static double limit(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
    static double unit(double x) { return limit(x, 0, 1); }
    static double smooth(double x) {
        x = unit(x);
        return x * x * (3 - 2 * x);
    }
    static double mix(double a, double b, double t) { return a + (b - a) * t; }
    static double wrap(double a) { return atan2(sin(a), cos(a)); }
    static double frac(double t) { return t - floor(t); }
    static double sign_y(int i) { return (i & 1) ? -1 : 1; }
    static double sign_x(int i) { return i < 2 ? 1 : -1; }
    static double shift(double t) { return smooth((t - transfer_delay) / transfer_duration); }

    // During yaw packet dropouts integrate the Euler yaw rate. Reject
    // discontinuities inconsistent with the gyro, including a jump on recovery.
    double heading(const float* o, double yaw) {
        const double rate = -4. * (o[4] * o[1] + o[5] * o[2]) / fmax(.5, o[4] * o[4] + o[5] * o[5]);
        const double observed = wrap(yaw - last_angle_);
        const double expected = dt * .5 * (rate + rate_);
        last_angle_ = yaw;
        rate_ = rate;
        if (!seen_) {
            yaw_offset_ = 0.;
            return yaw;
        }
        const double predicted = wrap(last_yaw_ + expected);
        if (fabs(observed) < 1.e-9)
            return predicted;
        if (fabs(wrap(yaw - yaw_offset_ - predicted)) > .05) {
            yaw_offset_ = wrap(yaw - predicted);
            return predicted;
        }
        return wrap(yaw - yaw_offset_);
    }

    // One complete gait period cancels the large cyclic knee motion.
    void preload(const float* o, bool active) {
        if (!active) {
            knee_sum_ = 0;
            samples_ = 0;
            return;
        }
        for (int i = 0; i < 4; ++i)
            knee_sum_ += sign_x(i) * (o[11 + 3 * i] - last_knee_[i]);
        if (++samples_ == 16) {
            const double extra = limit((knee_sum_ / 64. - 0.0325) * 28. + 2.5 * com_, -0.06, 0.125);
            support_ = mix(support_, extra, .36);
            knee_sum_ = 0;
            samples_ = 0;
        }
    }

    // Lateral motion of the *rim*, not the wheel centre. Yaw-correct the
    // difference of two body-frame lever arms. Nominal stance is only an
    // estimator: clipped updates cannot accumulate unlimited corrections.
    void measure(const float* o, double yaw, bool requested) {
        const double roll = atan2(-o[4], -o[5]);
        const double pitch = asin(limit(o[3], -1, 1));
        const double dyaw = wrap(yaw - last_yaw_);
        const bool first = frac(phase_ - dt / (2 * cycle)) < .5;
        double distance = 0, rolling = 0;
        for (int i = 0; i < 4; ++i) {
            const double s = sign_y(i), k = sign_x(i);
            const double a = o[9 + 3 * i] + s * .05 - roll;
            const double h = o[10 + 3 * i] - k * .35;
            const double n = o[11 + 3 * i] + k * .65;
            const double down = leg * (cos(h) + cos(h + n)) + radius;
            const double edge = s * lateral + (a >= 0 ? rim : -rim);
            const double z = s * hip_y * sin(roll) - edge * sin(a) - down * cos(a);
            Point p{(k * hip_x + leg * (sin(h) + sin(h + n))) * cos(pitch) + sin(pitch) * z,
                    s * hip_y * cos(roll) + edge * cos(a) - down * sin(a)};
            if (seen_ && ((k * s < 0) == first)) {
                distance += last_[i].y - p.y - .5 * dyaw * (p.x + last_[i].x);
                // Approximate no-slip forward velocity with leg and gyro terms.
                const double wy = 4. * (o[1] * cos(roll) - o[2] * sin(roll));
                const double wz = 4. * (o[1] * sin(roll) + o[2] * cos(roll));
                rolling -= .5 * (wy * z - wz * p.y +
                                 (down * o[26 + 3 * i] + (leg * cos(h + n) + radius) * o[27 + 3 * i] +
                                  radius * o[37 + i]) /
                                     .05);
            }
            last_[i] = p;
        }
        if (seen_) {
            vy_est_ += dt / (.12 + dt) * (limit(distance / (2 * dt), -.25, .25) - vy_est_);
            if (moving_ > 1.1 && requested) {
                vy_i_ = limit(vy_i_ + 3. * dt * (lateral_ - vy_est_), -.065, .065);
                com_ = limit(com_ - .26 * dt * roll, -.012, .012);
            }
        }
        vx_step_ = rolling;
        last_yaw_ = yaw;
        seen_ = true;
    }
    // The x coordinate stays over the hip. Invert the equal-link triangle
    // after undoing the abduction rotation and accounting for the wheel edge.
    Ref reference(double s, double k, double delta, double vy, double wz, double lift, double narrowing,
                  double height) const {
        const double p = frac(phase_ + delta / cycle + (s * k < 0 ? .5 : 0.));
        const double transfer = .5 - swing;
        double foot = 0;
        if (p >= swing && p < .5)
            foot = smooth((p - swing) / transfer);
        else if (p >= .5 && p < .5 + swing)
            foot = 1;
        else if (p >= .5 + swing)
            foot = smooth((1 - p) / transfer);
        const double up = p < swing ? sin(pi * p / swing) : 0;
        const double z = height - lift * 0.0132 * up * up;
        const double step = smooth((p / swing - .09) / .82);
        const double travel = step - p - .5 * (1 - swing);
        // Reposition one diagonal at a time. Keep its nominal track width
        // fixed through support, with a small compensating lead for compliance.
        const double lead = opening_ ? 0.35 : transfer_lead;
        const double t = moving_ + (opening_ ? -0.75 : 1.) * (delta + (lead - p) * cycle);
        const double swing_place = mix(shift(t + (opening_ ? cycle * 0.75 : -cycle)), shift(t), step);
        const double placement = releasing_ ? smooth(gait_) : 1.;
        const double place = mix(narrowing, swing_place, placement * (opening_ ? 0.9 : 1.24));
        const double side = s * mix(stand_w, walk_w, place) + center * place + com_ +
                            lift * cycle * (vy + k * hip_x * wz) * travel;
        const double y = side - s * hip_y;
        const double b = lateral + rim;
        const double l = sqrt(fmax(.01, z * z + y * y - b * b));
        return {atan2(s * b, l) - atan2(y, z), k * acos(limit((l - radius) / (2 * leg), .25, .9999)), y,
                foot, side};
    }

  public:
    void reset() { *this = Gait{}; }

    // Called AFTER storing the raw policy action for the next NN observation.
    // The output is an interpolation of joint targets, never a new gain.
    double apply(const float* o, double yaw, int frame, float* action) {
        if (frame < 150) {
            reset();
            return 0;
        }
        if (!isfinite(yaw)) {
            reset();
            return 0;
        }
        for (int i = 0; i < 57; ++i)
            if (!isfinite(o[i])) {
                reset();
                return 0;
            }
        for (int i = 0; i < 16; ++i)
            if (!isfinite(action[i])) {
                reset();
                return 0;
            }
        const double x = o[6], y = o[7], w = o[8];
        const double demand = fmax(fabs(x) / .135, fmax(fabs(y) / .078, fabs(w) / .15));
        const bool level = o[5] < -.985 && fabs(o[0]) < .35 && fabs(o[1]) < .35;
        if (started_ && !level)
            aborting_ = true;
        const bool flat = level && !aborting_;
        const bool small = demand <= (started_ ? 1.12 : 1.) && flat;
        const bool request = fmax(fabs(y), fabs(w)) > .002;
        if (!started_ && !(small && (request || fabs(x) > .002)))
            return 0;
        started_ = true;
        // Recover wide support one diagonal at a time before handing control back.
        // Hard attitude excursions take priority over the return sequence.
        opening_ = !small && flat && moving_ > 0.;
        const bool handoff = opening_ || (!small && flat && gait_ > 0.);
        share_ = unit(share_ + ((small || handoff) ? dt / .24 : -dt / .18));
        if (share_ <= 0.) {
            reset();
            return 0;
        }
        const double mix_in = smooth(share_);
        const bool step = (request && small) || opening_;
        releasing_ = !step;
        gait_ = unit(gait_ + (step ? dt / 0.37 : -dt / .18));
        const bool stepping = step || gait_ > 0.;
        forward_ = mix(forward_, flat ? limit(x, -0.52, 0.52) : 0., .25);
        lateral_ = mix(lateral_, small ? y : 0., .25);
        angular_ = mix(angular_, small ? w : 0., .25);
        const double gyro = 4. * o[2];
        omega_ = mix(omega_, gyro, dt / (dt + .15));
        if (stepping) {
            yaw = heading(o, yaw);
            if (!seen_)
                target_ = yaw;
            moving_ = opening_ ? fmax(0., moving_ - dt * 0.75)
                      : step   ? fmin(1.16, moving_ + dt)
                               : moving_;
            target_ = wrap(target_ + dt * last_turn_);
            measure(o, yaw, step && !opening_);
            phase_ = frac(phase_ + dt / cycle);
        } else {
            seen_ = false;
            vy_i_ = 0.;
            vy_est_ = 0.;
            target_ = yaw;
        }
        last_turn_ = step && !opening_ ? w : 0.;
        preload(o, step && !opening_ && moving_ > 1.1);
        const double gait = smooth(gait_);
        if (opening_) {
            com_ *= .92;
            vy_i_ *= .85;
        }
        const double narrow = shift(moving_);
        const double width = mix(stand_w, walk_w, narrow);
        const double height = mix(stand_h, walk_h, narrow);
        const double shift_y = center * narrow + com_;
        const double bias = (.024 - .745 * shift_y) / width;
        const double weight = mix(1.02, 1.038, narrow);
        double vx = -radius * (o[37] + o[38] + o[39] + o[40]) / (4 * .05);
        if (stepping && gait_ > .9 && moving_ > 1.1) {
            vx = limit(vx_step_, -1., 1.);
        }
        const double du = (fabs(forward_) > .003 || stepping) ? 4 * dt * (forward_ - vx) : -.12 * vx_i_;
        // A sustained wheel-speed deficit at saturated trim is evidence of
        // resistance, not a reason to keep adding thrust. Keep the nominal
        // command but bleed the trim until the next request or free rolling.
        if (stepping || !small || fabs(x) <= .002 || x * stalled_direction_ < 0.) {
            stall_time_ = stalled_direction_ = 0.;
        } else {
            const bool pushing = fabs(vx_i_) > .13 && vx_i_ * x > 0. && vx * x < .7 * x * x;
            stall_time_ = limit(stall_time_ + (pushing ? dt : -dt), 0., 1.6);
            if (stall_time_ >= 1.6)
                stalled_direction_ = x;
            if (stalled_direction_ != 0. && vx * x >= .9 * x * x && fabs(vx_i_) < .003)
                stall_time_ = stalled_direction_ = 0.;
        }
        vx_i_ = share_ * (stalled_direction_ != 0. ? .86 * vx_i_ : limit(vx_i_ + du, -.14, .14));
        // The two side gains account for the S10 mass asymmetry. The bounded
        // feedback estimates body travel without any world pose or contacts.
        double vy = (lateral_ >= 0 ? 2.13 : 1.3) * lateral_ - 0.0125 + vy_i_;
        if (stepping && !opening_ && moving_ > 1.1)
            vy += .12 * (lateral_ - vy_est_);
        vy = limit(vy, -.165, .165) * (1. - .21 * (1. - narrow));
        const double blend_out = 1. - narrow;
        const double kp = opening_ ? 9.0 : mix(3., 9.0, blend_out);
        const double wz = stepping ? 1.2 * angular_ + limit(kp * wrap(target_ - yaw), -.32, .32) +
                                         .02 * (angular_ - omega_)
                                   : 0.;
        const double brake = opening_ ? 0.7 : mix(1.15, 0.75, blend_out);
        const double rudder = opening_ ? 5.5 : mix(1., 1.2, blend_out);
        // As the diagonal wheel spacing changes, reactions alternate in yaw.
        // Counter the first harmonic of this moment using differential rolling.
        const double u = unit(.5 + (moving_ - transfer_delay - .5 * transfer_duration - 0.02) /
                                       (transfer_duration * 1.3));
        const double envelope = 4. * u * (1. - u);
        const double transient = opening_ ? 0.
                                          : (step ? 1. : gait) * envelope *
                                                (2.6 * sin(2 * pi * phase_) - 2.6 * cos(2 * pi * phase_));
        const double differential = rudder * wz + gait * brake * (angular_ - gyro) + transient;
        for (int i = 0; i < 4; ++i) {
            const double s = sign_y(i), k = sign_x(i);
            const Ref r = reference(s, k, 0, vy, wz, gait, narrow, height);
            const Ref a = reference(s, k, -dt, vy, wz, gait, narrow, height);
            const Ref b = reference(s, k, dt, vy, wz, gait, narrow, height);
            const double dx = (b.hip - a.hip) / (2 * dt);
            const double db = (b.half - a.half) / (2 * dt);
            const double ax = mix(0.1, .42, narrow) * (a.hip + b.hip - 2 * r.hip) / (dt * dt);
            const double ab = mix(0.75, .66, narrow) * (a.half + b.half - 2 * r.half) / (dt * dt);
            // Approximate inverse dynamics. Signed unloading is a position
            // preload, not a request for tensile ground reaction force.
            const double f =
                knee_load *
                (1 + gait * support_ + gait * (2 * r.weight - 1) * (weight + 0.65 * support_)) *
                (1 + bias * s * mix(.60, .72, narrow));
            const double tx =
                r.lever * f - s * 2.20 * cos(r.hip) + 4.48 * sin(r.hip) + .179 * ax - .0166 * s * k * ab;
            const double ty = -1.275 * cos(r.hip) * sin(r.half) + .0036 * s * k * ax - .0223 * ab;
            const double tk =
                (11.3 - f) * leg * sin(r.half) * cos(r.hip) - .0065 * s * k * ax + .00625 * ab;
            const double wheel = -(forward_ + vx_i_ - differential * r.y) / radius - 1.26 * db;
            const double q[] = {limit(r.hip + tx / 80. + .021 * dx, -.50, .50),
                                limit(-r.half + ty / 80. - .021 * db, -.95, .95),
                                limit(2 * r.half + tk / 80. + .042 * db, -1.65, 1.65)};
            action[3 * i] = float(mix(action[3 * i], (q[0] - .05 * s) / .125, mix_in));
            action[3 * i + 1] = float(mix(action[3 * i + 1], (q[1] + .35 * k) / .25, mix_in));
            action[3 * i + 2] = float(mix(action[3 * i + 2], (q[2] - .65 * k) / .25, mix_in));
            last_knee_[i] = action[3 * i + 2] * .25;
            action[12 + i] = float(mix(action[12 + i], limit(wheel, -12., 12.) / 5., mix_in));
        }
        return mix_in;
    }
};
} // namespace s10_precision
