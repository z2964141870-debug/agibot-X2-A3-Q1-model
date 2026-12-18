#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int N_BODIES = 26;
constexpr int N_FK_ACTIVE = 25;
constexpr int N_JOINTS = 22;
constexpr int N_TRACKED = 14;
constexpr int N_ANKLES = 2;
constexpr int N_ENDPOINTS = 4;
constexpr int N_SPHERES = 5;
constexpr int W_LEN = 11;

struct KinState {
    bool initialized = false;
    int32_t fk_parent[N_BODIES]{};
    int32_t joint_idx[N_BODIES]{};
    float off_p[N_BODIES][3]{};
    float off_R[N_BODIES][9]{};
    float axes[N_BODIES][3]{};
    float tpose_inv14[N_TRACKED][9]{};
    float r_tpose_ank[N_ANKLES][9]{};
    int32_t tracked_14[N_TRACKED]{};
    int32_t ankles_2[N_ANKLES]{};
    int32_t endpoints_4[N_ENDPOINTS]{};
    float foot_spheres[N_SPHERES][3]{};
    float default_q[N_JOINTS]{};
    float static_lo[N_JOINTS]{};
    float static_hi[N_JOINTS]{};
    float kp[N_JOINTS]{};
    float kd[N_JOINTS]{};
    float eff[N_JOINTS]{};
    float action_scale = 0.5f;
    float action_clip = 4.0f;
    float bridge_slew_rad = 0.20f;
    int32_t bridge_engage_steps = 5;
    float ctrl_hz = 50.0f;
    float ctrl_dt = 0.02f;
    float cgfa_gamma_loco = 0.96f;
    float cgfa_bound_m = 0.25f;
    float foot_sphere_radius_m = 0.002f;
};

static KinState K;

inline void mv3(const float* m, const float* v, float* out) {
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

inline void mtv3(const float* m, const float* v, float* out) {
    out[0] = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
    out[1] = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
    out[2] = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
}

inline void mm3(const float* a, const float* b, float* out) {
    for (int r = 0; r < 3; ++r) {
        const float a0 = a[r * 3 + 0];
        const float a1 = a[r * 3 + 1];
        const float a2 = a[r * 3 + 2];
        out[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        out[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        out[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
}

inline void mtm3(const float* a, const float* b, float* out) {
    for (int r = 0; r < 3; ++r) {
        const float a0 = a[0 * 3 + r];
        const float a1 = a[1 * 3 + r];
        const float a2 = a[2 * 3 + r];
        out[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        out[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        out[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
}

inline void cross3(const float* a, const float* b, float* out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline void shepperd_unit_quat(const float* m, float* q) {
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];

    const float qw = 0.5f * std::sqrt(std::max(1.0f + m00 + m11 + m22, 0.0f) + 1e-12f);
    const float qx = 0.5f * std::sqrt(std::max(1.0f + m00 - m11 - m22, 0.0f) + 1e-12f);
    const float qy = 0.5f * std::sqrt(std::max(1.0f - m00 + m11 - m22, 0.0f) + 1e-12f);
    const float qz = 0.5f * std::sqrt(std::max(1.0f - m00 - m11 + m22, 0.0f) + 1e-12f);

    float qs[4] = {qw, qx, qy, qz};
    int idx = 0;
    for (int k = 1; k < 4; ++k) {
        if (qs[k] > qs[idx]) idx = k;
    }
    if (idx == 0) {
        q[0] = qw;
        q[1] = (m21 - m12) / (4.0f * qw);
        q[2] = (m02 - m20) / (4.0f * qw);
        q[3] = (m10 - m01) / (4.0f * qw);
    } else if (idx == 1) {
        q[0] = (m21 - m12) / (4.0f * qx);
        q[1] = qx;
        q[2] = (m01 + m10) / (4.0f * qx);
        q[3] = (m02 + m20) / (4.0f * qx);
    } else if (idx == 2) {
        q[0] = (m02 - m20) / (4.0f * qy);
        q[1] = (m01 + m10) / (4.0f * qy);
        q[2] = qy;
        q[3] = (m12 + m21) / (4.0f * qy);
    } else {
        q[0] = (m10 - m01) / (4.0f * qz);
        q[1] = (m02 + m20) / (4.0f * qz);
        q[2] = (m12 + m21) / (4.0f * qz);
        q[3] = qz;
    }
    const float qn = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-8f);
    for (int k = 0; k < 4; ++k) q[k] /= qn;
}

inline void yaw_mat(const float* Rf, float* H) {
    float q[4];
    shepperd_unit_quat(Rf, q);
    const float qw = q[0], qz = q[3];
    const float den_pol = qw * qw + qz * qz;
    const float r_xy_sq = Rf[6] * Rf[6] + Rf[7] * Rf[7];
    const bool is_exact_inv = (Rf[8] < 0.0f) && ((r_xy_sq < 1e-12f) || (den_pol < 1e-12f));

    float c, s;
    if (is_exact_inv) {
        const float fx = Rf[0], fy = Rf[3];
        const float n_fb = std::sqrt(fx * fx + fy * fy + 1e-16f);
        c = (n_fb >= 1e-5f) ? (fx / n_fb) : 1.0f;
        s = (n_fb >= 1e-5f) ? (fy / n_fb) : 0.0f;
    } else {
        const float safe_pol = std::max(den_pol, 1e-20f);
        c = (qw * qw - qz * qz) / safe_pol;
        s = (2.0f * qw * qz) / safe_pol;
    }
    H[0] = c;    H[1] = -s;   H[2] = 0.0f;
    H[3] = s;    H[4] = c;    H[5] = 0.0f;
    H[6] = 0.0f; H[7] = 0.0f; H[8] = 1.0f;
}

inline void so3_log(const float* m, float* out) {
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];

    const float qw = 0.5f * std::sqrt(std::max(1.0f + m00 + m11 + m22, 1e-12f));
    const float qx = 0.5f * std::sqrt(std::max(1.0f + m00 - m11 - m22, 1e-12f));
    const float qy = 0.5f * std::sqrt(std::max(1.0f - m00 + m11 - m22, 1e-12f));
    const float qz = 0.5f * std::sqrt(std::max(1.0f - m00 - m11 + m22, 1e-12f));

    float q[4];
    float qs[4] = {qw, qx, qy, qz};
    int idx = 0;
    for (int k = 1; k < 4; ++k) {
        if (qs[k] > qs[idx]) idx = k;
    }
    if (idx == 0) {
        q[0] = qw;
        q[1] = (m21 - m12) / (4.0f * qw);
        q[2] = (m02 - m20) / (4.0f * qw);
        q[3] = (m10 - m01) / (4.0f * qw);
    } else if (idx == 1) {
        q[0] = (m21 - m12) / (4.0f * qx);
        q[1] = qx;
        q[2] = (m01 + m10) / (4.0f * qx);
        q[3] = (m02 + m20) / (4.0f * qx);
    } else if (idx == 2) {
        q[0] = (m02 - m20) / (4.0f * qy);
        q[1] = (m01 + m10) / (4.0f * qy);
        q[2] = qy;
        q[3] = (m12 + m21) / (4.0f * qy);
    } else {
        q[0] = (m10 - m01) / (4.0f * qz);
        q[1] = (m02 + m20) / (4.0f * qz);
        q[2] = (m12 + m21) / (4.0f * qz);
        q[3] = qz;
    }
    const float qn = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-8f);
    for (int k = 0; k < 4; ++k) q[k] /= qn;

    const float w_comp = q[0], vx = q[1], vy = q[2], vz = q[3];
    bool axis_pos = (std::fabs(vz) > 1e-5f) ? (vz >= 0.0f)
                  : ((std::fabs(vy) > 1e-5f) ? (vy >= 0.0f) : (vx >= 0.0f));
    bool pos_hemi = (std::fabs(w_comp) > 1e-5f) ? (w_comp >= 0.0f) : axis_pos;
    if (!pos_hemi) {
        for (int k = 0; k < 4; ++k) q[k] = -q[k];
    }

    const float w_pos = std::max(q[0], 0.0f);
    const float sin_half = std::sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1e-16f);
    const float half_ang = std::atan2(sin_half, w_pos);
    const float scale = (sin_half < 1e-4f)
                      ? (2.0f / std::max(w_pos, 0.5f))
                      : (2.0f * half_ang / sin_half);
    out[0] = q[1] * scale;
    out[1] = q[2] * scale;
    out[2] = q[3] * scale;
}

inline void tilt_from_gravity(const float* g, float* M) {
    const float g_norm_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    float ux = 0.0f, uy = 0.0f, uz = 1.0f;
    if (g_norm_sq > 1e-10f) {
        const float invn = -1.0f / std::sqrt(g_norm_sq + 1e-12f);
        ux = g[0] * invn;
        uy = g[1] * invn;
        uz = g[2] * invn;
    }
    const float r_xy_sq = ux * ux + uy * uy;
    if ((uz < 0.0f) && (r_xy_sq < 1e-12f)) {
        M[0] = 1.0f;  M[1] = 0.0f;  M[2] = -ux;
        M[3] = 0.0f;  M[4] = -1.0f; M[5] = -uy;
        M[6] = ux;    M[7] = uy;    M[8] = uz;
        return;
    }
    const float k = (uz >= 0.0f) ? (1.0f / (1.0f + std::max(uz, 0.0f))) : ((1.0f - uz) / r_xy_sq);
    M[0] = 1.0f - ux * ux * k;
    M[1] = -ux * uy * k;
    M[2] = -ux;
    M[3] = M[1];
    M[4] = 1.0f - uy * uy * k;
    M[5] = -uy;
    M[6] = ux;
    M[7] = uy;
    M[8] = uz;
}

inline void axis_angle_mat(const float* ax, float ang, float* rj) {
    const float s = std::sin(ang);
    const float c = std::cos(ang);
    const float omc = 1.0f - c;
    const float k01 = -ax[2], k02 = ax[1];
    const float k10 = ax[2],  k12 = -ax[0];
    const float k20 = -ax[1], k21 = ax[0];
    // K^2 entries
    const float k2_00 = k01 * k10 + k02 * k20;
    const float k2_01 = k02 * k21;
    const float k2_02 = k01 * k12;
    const float k2_10 = k12 * k20;
    const float k2_11 = k10 * k01 + k12 * k21;
    const float k2_12 = k10 * k02;
    const float k2_20 = k21 * k10;
    const float k2_21 = k20 * k01;
    const float k2_22 = k20 * k02 + k21 * k12;

    rj[0] = 1.0f + 0.0f * s + k2_00 * omc;
    rj[1] = k01 * s + k2_01 * omc;
    rj[2] = k02 * s + k2_02 * omc;
    rj[3] = k10 * s + k2_10 * omc;
    rj[4] = 1.0f + 0.0f * s + k2_11 * omc;
    rj[5] = k12 * s + k2_12 * omc;
    rj[6] = k20 * s + k2_20 * omc;
    rj[7] = k21 * s + k2_21 * omc;
    rj[8] = 1.0f + 0.0f * s + k2_22 * omc;
}

}  // namespace

extern "C" {

int yq52_init_kin(
    const int32_t* fk_parent25,
    const int32_t* joint_idx25,
    const float* off_p25x3,
    const float* off_R25x9,
    const float* axes25x3,
    const float* tpose_inv14x9,
    const float* r_tpose_ank2x9,
    const int32_t* tracked14,
    const int32_t* ankles2,
    const int32_t* endpoints4,
    const float* foot_spheres5x3,
    const float* default_q22,
    const float* static_lo22,
    const float* static_hi22,
    const float* kp22,
    const float* kd22,
    const float* eff22,
    float action_scale,
    float action_clip,
    float bridge_slew_rad,
    int32_t bridge_engage_steps,
    float ctrl_hz,
    float ctrl_dt,
    float cgfa_gamma_loco,
    float cgfa_bound_m,
    float foot_sphere_radius_m) {
    std::memcpy(K.fk_parent, fk_parent25, sizeof(K.fk_parent));
    std::memcpy(K.joint_idx, joint_idx25, sizeof(K.joint_idx));
    std::memcpy(K.off_p, off_p25x3, sizeof(K.off_p));
    std::memcpy(K.off_R, off_R25x9, sizeof(K.off_R));
    std::memcpy(K.axes, axes25x3, sizeof(K.axes));
    std::memcpy(K.tpose_inv14, tpose_inv14x9, sizeof(K.tpose_inv14));
    std::memcpy(K.r_tpose_ank, r_tpose_ank2x9, sizeof(K.r_tpose_ank));
    std::memcpy(K.tracked_14, tracked14, sizeof(K.tracked_14));
    std::memcpy(K.ankles_2, ankles2, sizeof(K.ankles_2));
    std::memcpy(K.endpoints_4, endpoints4, sizeof(K.endpoints_4));
    std::memcpy(K.foot_spheres, foot_spheres5x3, sizeof(K.foot_spheres));
    std::memcpy(K.default_q, default_q22, sizeof(K.default_q));
    std::memcpy(K.static_lo, static_lo22, sizeof(K.static_lo));
    std::memcpy(K.static_hi, static_hi22, sizeof(K.static_hi));
    std::memcpy(K.kp, kp22, sizeof(K.kp));
    std::memcpy(K.kd, kd22, sizeof(K.kd));
    std::memcpy(K.eff, eff22, sizeof(K.eff));
    K.action_scale = action_scale;
    K.action_clip = action_clip;
    K.bridge_slew_rad = bridge_slew_rad;
    K.bridge_engage_steps = bridge_engage_steps;
    K.ctrl_hz = ctrl_hz;
    K.ctrl_dt = ctrl_dt;
    K.cgfa_gamma_loco = cgfa_gamma_loco;
    K.cgfa_bound_m = cgfa_bound_m;
    K.foot_sphere_radius_m = foot_sphere_radius_m;
    K.initialized = true;
    return 0;
}

int yq52_fk14_canonical(
    const float* root_p3,
    const float* root_R9,
    const float* q22,
    float* out_bp14x3,
    float* out_bR14x9,
    float* out_gaps2) {
    if (!K.initialized) return -1;
    float pos[N_BODIES][3];
    float rot[N_BODIES][9];
    std::memcpy(pos[0], root_p3, 3 * sizeof(float));
    std::memcpy(rot[0], root_R9, 9 * sizeof(float));

    for (int i = 1; i < N_BODIES; ++i) {
        const int pi = K.fk_parent[i];
        float dp[3];
        mv3(rot[pi], K.off_p[i], dp);
        pos[i][0] = pos[pi][0] + dp[0];
        pos[i][1] = pos[pi][1] + dp[1];
        pos[i][2] = pos[pi][2] + dp[2];

        float r_base[9];
        mm3(rot[pi], K.off_R[i], r_base);
        const int j = K.joint_idx[i];
        if (j >= 0) {
            float rj[9];
            axis_angle_mat(K.axes[i], q22[j], rj);
            mm3(r_base, rj, rot[i]);
        } else {
            std::memcpy(rot[i], r_base, 9 * sizeof(float));
        }
    }

    for (int k = 0; k < N_TRACKED; ++k) {
        const int bid = K.tracked_14[k];
        std::memcpy(out_bp14x3 + k * 3, pos[bid], 3 * sizeof(float));
        mm3(rot[bid], K.tpose_inv14[k], out_bR14x9 + k * 9);
    }

    for (int f = 0; f < N_ANKLES; ++f) {
        const int ak = K.ankles_2[f];
        float r_link[9];
        mm3(out_bR14x9 + ak * 9, K.r_tpose_ank[f], r_link);
        float min_h = 1e9f;
        for (int s = 0; s < N_SPHERES; ++s) {
            const float dz = r_link[6] * K.foot_spheres[s][0]
                           + r_link[7] * K.foot_spheres[s][1]
                           + r_link[8] * K.foot_spheres[s][2];
            const float h = out_bp14x3[ak * 3 + 2] + dz - K.foot_sphere_radius_m;
            if (h < min_h) min_h = h;
        }
        out_gaps2[f] = min_h;
    }
    return 0;
}

int yq52_infer_pre(
    const float* q22,
    const float* qd22,
    const float* omega3,
    const float* robot_R9,
    const float* prev_sent_action22,
    const float* w_q11x22,
    const float* w_p11x3,
    const float* w_R11x9,
    const float* w_c11x2,
    const float* w_bp11x14x3,
    const float* w_bR11x14x9,
    const float* w_age11,
    const float* w_trust11,
    float* e_sess_inout2,
    float* out_obs72,
    float* out_goal610,
    float* out_fb166) {
    if (!K.initialized) return -1;

    // 1. build_obs72_np
    for (int j = 0; j < N_JOINTS; ++j) {
        out_obs72[j] = q22[j] - K.default_q[j];
        out_obs72[22 + j] = qd22[j];
        out_obs72[50 + j] = prev_sent_action22[j];
    }
    out_obs72[44] = omega3[0];
    out_obs72[45] = omega3[1];
    out_obs72[46] = omega3[2];
    const float gb[3] = {-robot_R9[6], -robot_R9[7], -robot_R9[8]};
    out_obs72[47] = gb[0];
    out_obs72[48] = gb[1];
    out_obs72[49] = gb[2];

    // 2. fk14_with_vel_np
    float pos[N_BODIES][3]{};
    float rot[N_BODIES][9]{};
    float vel[N_BODIES][3]{};
    float omg[N_BODIES][3]{};
    rot[0][0] = 1.0f; rot[0][4] = 1.0f; rot[0][8] = 1.0f;

    for (int i = 1; i < N_FK_ACTIVE; ++i) {
        const int pi = K.fk_parent[i];
        float dp[3], c_ov[3], r_base[9];
        mv3(rot[pi], K.off_p[i], dp);
        pos[i][0] = pos[pi][0] + dp[0];
        pos[i][1] = pos[pi][1] + dp[1];
        pos[i][2] = pos[pi][2] + dp[2];

        cross3(omg[pi], dp, c_ov);
        vel[i][0] = vel[pi][0] + c_ov[0];
        vel[i][1] = vel[pi][1] + c_ov[1];
        vel[i][2] = vel[pi][2] + c_ov[2];

        mm3(rot[pi], K.off_R[i], r_base);
        const int j = K.joint_idx[i];
        if (j >= 0) {
            float rj[9], ax_w[3];
            axis_angle_mat(K.axes[i], q22[j], rj);
            mm3(r_base, rj, rot[i]);
            mv3(r_base, K.axes[i], ax_w);
            const float qdj = qd22[j];
            omg[i][0] = omg[pi][0] + ax_w[0] * qdj;
            omg[i][1] = omg[pi][1] + ax_w[1] * qdj;
            omg[i][2] = omg[pi][2] + ax_w[2] * qdj;
        } else {
            std::memcpy(rot[i], r_base, 9 * sizeof(float));
            std::memcpy(omg[i], omg[pi], 3 * sizeof(float));
        }
    }

    float p14[N_TRACKED][3], rb14[N_TRACKED][9], v14[N_TRACKED][3], w14[N_TRACKED][3];
    for (int k = 0; k < N_TRACKED; ++k) {
        const int bid = K.tracked_14[k];
        std::memcpy(p14[k], pos[bid], 3 * sizeof(float));
        mm3(rot[bid], K.tpose_inv14[k], rb14[k]);
        std::memcpy(v14[k], vel[bid], 3 * sizeof(float));
        std::memcpy(w14[k], omg[bid], 3 * sizeof(float));
    }

    // 3. estimate_foot_vel_np (ref_contact = w_c11[1])
    float M_tilt[9];
    tilt_from_gravity(gb, M_tilt);
    float z_foot[N_ANKLES]{};
    float v_pel_h_per_foot[N_ANKLES][2]{};

    for (int f = 0; f < N_ANKLES; ++f) {
        const int ak = K.ankles_2[f];
        float p_s[N_SPHERES][3], v_s[N_SPHERES][3], z_s[N_SPHERES];
        float w_tot[3] = {omega3[0] + w14[ak][0], omega3[1] + w14[ak][1], omega3[2] + w14[ak][2]};
        float c_op[3];
        cross3(omega3, p14[ak], c_op);

        float z_max_logit = -1e30f;
        float logits[N_SPHERES];
        for (int s = 0; s < N_SPHERES; ++s) {
            float rel_s[3];
            mv3(rb14[ak], K.foot_spheres[s], rel_s);
            p_s[s][0] = p14[ak][0] + rel_s[0];
            p_s[s][1] = p14[ak][1] + rel_s[1];
            p_s[s][2] = p14[ak][2] + rel_s[2];

            float c_wr[3];
            cross3(w_tot, rel_s, c_wr);
            v_s[s][0] = v14[ak][0] + c_op[0] + c_wr[0];
            v_s[s][1] = v14[ak][1] + c_op[1] + c_wr[1];
            v_s[s][2] = v14[ak][2] + c_op[2] + c_wr[2];

            z_s[s] = M_tilt[6] * p_s[s][0] + M_tilt[7] * p_s[s][1] + M_tilt[8] * p_s[s][2];
            logits[s] = -z_s[s] / 0.008f;
            if (logits[s] > z_max_logit) z_max_logit = logits[s];
        }
        float exp_l[N_SPHERES], exp_sum = 0.0f;
        for (int s = 0; s < N_SPHERES; ++s) {
            exp_l[s] = std::exp(logits[s] - z_max_logit);
            exp_sum += exp_l[s];
        }
        float v_foot_body[3]{};
        float zf = 0.0f;
        for (int s = 0; s < N_SPHERES; ++s) {
            const float ws = exp_l[s] / exp_sum;
            v_foot_body[0] += ws * v_s[s][0];
            v_foot_body[1] += ws * v_s[s][1];
            v_foot_body[2] += ws * v_s[s][2];
            zf += ws * z_s[s];
        }
        z_foot[f] = zf;
        v_pel_h_per_foot[f][0] = -(M_tilt[0] * v_foot_body[0] + M_tilt[1] * v_foot_body[1] + M_tilt[2] * v_foot_body[2]);
        v_pel_h_per_foot[f][1] = -(M_tilt[3] * v_foot_body[0] + M_tilt[4] * v_foot_body[1] + M_tilt[5] * v_foot_body[2]);
    }

    const float z_min = std::min(z_foot[0], z_foot[1]);
    float rc_c[N_ANKLES], rc_cred[N_ANKLES], w_f[N_ANKLES];
    for (int f = 0; f < N_ANKLES; ++f) {
        rc_c[f] = std::clamp(w_c11x2[1 * 2 + f], 0.0f, 1.0f);
        rc_cred[f] = std::clamp((rc_c[f] - 0.15f) / 0.85f, 0.0f, 1.0f);
        const float w_h = std::exp(-(z_foot[f] - z_min) / 0.015f);
        w_f[f] = w_h * rc_cred[f];
    }
    const float has_support = (std::max(rc_c[0], rc_c[1]) >= 0.15f) ? 1.0f : 0.0f;
    const float w_sum = w_f[0] + w_f[1];
    float v_raw_h[2] = {0.0f, 0.0f};
    if (w_sum > 1e-6f) {
        v_raw_h[0] = (w_f[0] * v_pel_h_per_foot[0][0] + w_f[1] * v_pel_h_per_foot[1][0]) / w_sum;
        v_raw_h[1] = (w_f[0] * v_pel_h_per_foot[0][1] + w_f[1] * v_pel_h_per_foot[1][1]) / w_sum;
    }
    v_raw_h[0] = std::clamp(v_raw_h[0], -4.0f, 4.0f);
    v_raw_h[1] = std::clamp(v_raw_h[1], -4.0f, 4.0f);
    const float v_est_h[2] = {v_raw_h[0] * has_support, v_raw_h[1] * has_support};

    const float uz_z = M_tilt[8], uz_x = M_tilt[6];
    const float c_tilt = std::clamp((uz_z - 0.55f) / 0.25f, 0.0f, 1.0f);
    const float c_fwd_rank = std::clamp((1.0f - uz_x * uz_x) / 0.04f, 0.0f, 1.0f);
    const float c_stance = std::max(rc_cred[0], rc_cred[1]) * has_support;
    const float om_norm = std::sqrt(omega3[0] * omega3[0] + omega3[1] * omega3[1] + omega3[2] * omega3[2]);
    const float c_omega = std::clamp(1.0f - std::max(om_norm - 3.5f, 0.0f) / 4.0f, 0.20f, 1.0f);
    const float vel_conf = std::clamp(c_tilt * c_fwd_rank * c_stance * c_omega, 0.0f, 1.0f);

    // 4. update_cgfa_xy_np (align_R = None)
    float H_rob[9];
    yaw_mat(robot_R9, H_rob);
    const float dp_ref_x = w_p11x3[1 * 3 + 0] - w_p11x3[0 * 3 + 0];
    const float dp_ref_y = w_p11x3[1 * 3 + 1] - w_p11x3[0 * 3 + 1];
    const float dp_rob_x = (H_rob[0] * v_est_h[0] + H_rob[1] * v_est_h[1]) * K.ctrl_dt;
    const float dp_rob_y = (H_rob[3] * v_est_h[0] + H_rob[4] * v_est_h[1]) * K.ctrl_dt;
    const float tr1 = std::clamp(w_trust11[1], 0.0f, 1.0f);
    const float loc_conf = std::clamp(vel_conf * tr1, 0.0f, 1.0f);
    const float raw_ex = K.cgfa_gamma_loco * e_sess_inout2[0] + loc_conf * (dp_ref_x - dp_rob_x);
    const float raw_ey = K.cgfa_gamma_loco * e_sess_inout2[1] + loc_conf * (dp_ref_y - dp_rob_y);
    const float e_norm = std::sqrt(raw_ex * raw_ex + raw_ey * raw_ey + 1e-12f);
    const float e_scale = std::min(1.0f, K.cgfa_bound_m / e_norm);
    const float e_sx = raw_ex * e_scale;
    const float e_sy = raw_ey * e_scale;
    e_sess_inout2[0] = e_sx;
    e_sess_inout2[1] = e_sy;
    const float e_hx = H_rob[0] * e_sx + H_rob[3] * e_sy;
    const float e_hy = H_rob[1] * e_sx + H_rob[4] * e_sy;

    // 5. build_goal610_np (10 frames k = 1..10, frame stride = 61)
    float H_prev[9];
    yaw_mat(w_R11x9, H_prev);
    const float* p0 = w_p11x3;
    for (int k = 1; k < W_LEN; ++k) {
        float* gf = out_goal610 + (k - 1) * 61;
        const float* qk = w_q11x22 + k * N_JOINTS;
        const float* qkm1 = w_q11x22 + (k - 1) * N_JOINTS;
        const float qd_mul = 0.1f * K.ctrl_hz;
        for (int j = 0; j < N_JOINTS; ++j) {
            gf[j] = qk[j];
            gf[22 + j] = (qk[j] - qkm1[j]) * qd_mul;
        }
        const float* pk = w_p11x3 + k * 3;
        const float* pkm1 = w_p11x3 + (k - 1) * 3;
        const float dp_all[3] = {pk[0] - p0[0], pk[1] - p0[1], pk[2] - p0[2]};
        float d_hdg[3];
        mtv3(H_prev, dp_all, d_hdg);
        gf[44] = d_hdg[0];
        gf[45] = d_hdg[1];
        gf[46] = pk[2];

        float rel_R[9];
        mtm3(robot_R9, w_R11x9 + k * 9, rel_R);
        std::memcpy(gf + 47, rel_R, 6 * sizeof(float));

        const float vw[3] = {(pk[0] - pkm1[0]) * K.ctrl_hz, (pk[1] - pkm1[1]) * K.ctrl_hz, (pk[2] - pkm1[2]) * K.ctrl_hz};
        float vh[3];
        mtv3(H_prev, vw, vh);
        gf[53] = vh[0];
        gf[54] = vh[1];
        gf[55] = vh[2];

        float dR[9], wl[3], ww[3], wh[3];
        mtm3(w_R11x9 + (k - 1) * 9, w_R11x9 + k * 9, dR);
        so3_log(dR, wl);
        wl[0] *= K.ctrl_hz; wl[1] *= K.ctrl_hz; wl[2] *= K.ctrl_hz;
        mv3(w_R11x9 + (k - 1) * 9, wl, ww);
        mtv3(H_prev, ww, wh);
        gf[56] = wh[0];
        gf[57] = wh[1];
        gf[58] = wh[2];

        gf[59] = w_c11x2[k * 2 + 0];
        gf[60] = w_c11x2[k * 2 + 1];
    }

    // 6. build_feedback166_np (4 frames f = 1..4)
    // Layout: err_ep[48], err_ank_R6[48], pel_fb56[56], vh[2], exy[2], conf[2], age[4], trust[4]
    const float* bp0_pel = w_bp11x14x3;  // frame 0, joint 0
    for (int f = 0; f < 4; ++f) {
        const int fi = f + 1;
        // err_ep (4 endpoints * 3 = 12 per f)
        for (int e = 0; e < N_ENDPOINTS; ++e) {
            const int ep_id = K.endpoints_4[e];
            const float* bpe = w_bp11x14x3 + (fi * N_TRACKED + ep_id) * 3;
            const float dp[3] = {bpe[0] - bp0_pel[0], bpe[1] - bp0_pel[1], bpe[2] - bp0_pel[2]};
            float tgt[3];
            mtv3(robot_R9, dp, tgt);
            float* out_e = out_fb166 + (f * N_ENDPOINTS + e) * 3;
            out_e[0] = tgt[0] - p14[ep_id][0];
            out_e[1] = tgt[1] - p14[ep_id][1];
            out_e[2] = tgt[2] - p14[ep_id][2];
        }
        // err_ank_R6 (2 ankles * 6 = 12 per f)
        for (int a = 0; a < N_ANKLES; ++a) {
            const int ak_id = K.ankles_2[a];
            const float* bRa = w_bR11x14x9 + (fi * N_TRACKED + ak_id) * 9;
            float tgt_R[9], err_R[9];
            mtm3(robot_R9, bRa, tgt_R);
            mtm3(rb14[ak_id], tgt_R, err_R);
            std::memcpy(out_fb166 + 48 + (f * N_ANKLES + a) * 6, err_R, 6 * sizeof(float));
        }
        // pel_fb56 (14 per f)
        float* pf = out_fb166 + 96 + f * 14;
        const float* bp_fi = w_bp11x14x3 + (fi * N_TRACKED) * 3;
        const float* bp_fm1 = w_bp11x14x3 + ((fi - 1) * N_TRACKED) * 3;
        const float dp_pel[3] = {bp_fi[0] - bp0_pel[0], bp_fi[1] - bp0_pel[1], bp_fi[2] - bp0_pel[2]};
        mtv3(robot_R9, dp_pel, pf);
        float rot_pel_b[9];
        mtm3(robot_R9, w_bR11x14x9 + (fi * N_TRACKED) * 9, rot_pel_b);
        std::memcpy(pf + 3, rot_pel_b, 6 * sizeof(float));
        const float vp_w[3] = {
            (bp_fi[0] - bp_fm1[0]) * K.ctrl_hz,
            (bp_fi[1] - bp_fm1[1]) * K.ctrl_hz,
            (bp_fi[2] - bp_fm1[2]) * K.ctrl_hz,
        };
        mtv3(robot_R9, vp_w, pf + 9);
        pf[12] = w_c11x2[fi * 2 + 0];
        pf[13] = w_c11x2[fi * 2 + 1];
    }
    out_fb166[152] = v_est_h[0];
    out_fb166[153] = v_est_h[1];
    out_fb166[154] = e_hx;
    out_fb166[155] = e_hy;
    out_fb166[156] = vel_conf;
    out_fb166[157] = loc_conf;
    for (int f = 0; f < 4; ++f) {
        out_fb166[158 + f] = w_age11[f + 1];
        out_fb166[162 + f] = w_trust11[f + 1];
    }
    return 0;
}

int yq52_apply_bridge(
    const float* a_raw22,
    const float* q_m22,
    const float* qd_m22,
    const float* u_prev22,
    const float* q_init22,
    int64_t age_step,
    float* out_u_sent22,
    float* out_a_sent22,
    float* out_pd_excess22) {
    if (!K.initialized) return -1;
    bool use_eng = (q_init22 != nullptr) && (K.bridge_engage_steps > 0) && (age_step < K.bridge_engage_steps);
    float blend = 1.0f;
    if (use_eng) {
        const float frac = std::clamp(static_cast<float>(age_step + 1) / static_cast<float>(K.bridge_engage_steps), 0.0f, 1.0f);
        blend = 0.5f * (1.0f - std::cos(3.14159265358979323846f * frac));
    }

    for (int j = 0; j < N_JOINTS; ++j) {
        const float a_clip = std::clamp(a_raw22[j], -K.action_clip, K.action_clip);
        const float q_req = K.default_q[j] + K.action_scale * a_clip;
        const float q_eng = use_eng ? (q_init22[j] + blend * (q_req - q_init22[j])) : q_req;

        const float up_safe = std::clamp(u_prev22[j], K.static_lo[j], K.static_hi[j]);
        const float kin_lo = std::max(K.static_lo[j], up_safe - K.bridge_slew_rad);
        const float kin_hi = std::min(K.static_hi[j], up_safe + K.bridge_slew_rad);

        const float q_zero_tau = q_m22[j] + (K.kd[j] * qd_m22[j]) / K.kp[j];
        const float dq_pd = K.eff[j] / K.kp[j];
        const float pd_lo = q_zero_tau - dq_pd;
        const float pd_hi = q_zero_tau + dq_pd;

        const float all_lo = std::max(kin_lo, pd_lo);
        const float all_hi = std::min(kin_hi, pd_hi);

        float u_sent;
        if (all_lo > all_hi) {
            u_sent = std::clamp(q_zero_tau, kin_lo, kin_hi);
        } else {
            u_sent = std::clamp(q_eng, all_lo, all_hi);
        }
        out_u_sent22[j] = u_sent;
        out_a_sent22[j] = std::clamp((u_sent - K.default_q[j]) / K.action_scale, -K.action_clip, K.action_clip);
        const float tau = std::fabs(K.kp[j] * (u_sent - q_m22[j]) - K.kd[j] * qd_m22[j]);
        out_pd_excess22[j] = std::max(0.0f, tau - K.eff[j]);
    }
    return 0;
}

}  // extern "C"
