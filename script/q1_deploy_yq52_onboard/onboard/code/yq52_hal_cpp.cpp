#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <aimdk_msgs/msg/joint_command.hpp>
#include <aimdk_msgs/msg/joint_command_array.hpp>
#include <aimdk_msgs/msg/joint_state_array.hpp>

namespace {

constexpr int N_JOINTS = 22;
constexpr double HAL_DT_S = 0.002;
constexpr double FEEDBACK_STALE_S = 0.080;
constexpr double TARGET_STALE_S = 0.150;

constexpr std::array<const char*, N_JOINTS> kJointNames = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
};

inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void update_max(std::atomic<int>& dst, int val) {
    int prev = dst.load(std::memory_order_relaxed);
    while (val > prev && !dst.compare_exchange_weak(prev, val, std::memory_order_relaxed)) {
    }
}

struct StateLogEntry {
    int64_t now_ns;
    int64_t stamp_ns;
    char mode[24];
};

struct CmdLogEntry {
    int64_t send_ns;
    int64_t stamp_ns;
    uint32_t seq;
    char mode[24];
};

inline void copy_mode(char (&dst)[24], const char* src) {
    if (!src) {
        dst[0] = '\0';
        return;
    }
    const size_t n = std::min<size_t>(std::strlen(src), sizeof(dst) - 1);
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

inline void configure_thread(int cpu_id, int rr_prio) {
#if defined(__aarch64__)
    if (cpu_id >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu_id, &mask);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    }
    sched_param sp{};
    if (rr_prio > 0) {
        sp.sched_priority = rr_prio;
        (void)pthread_setschedparam(pthread_self(), SCHED_RR, &sp);
    } else {
        sp.sched_priority = 0;
        (void)pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
    }
#else
    (void)cpu_id;
    (void)rr_prio;
#endif
}

class Yq52HalEngine {
public:
    int start(int readonly, const char* log_dir,
              const float* static_lo22, const float* static_hi22,
              const float* kp22, const float* kd22, const float* eff22) {
        if (running_.load()) return -1;

        readonly_ = (readonly != 0);
        log_dir_ = (log_dir && log_dir[0]) ? std::string(log_dir) : std::string();
        std::memcpy(static_lo_.data(), static_lo22, sizeof(static_lo_));
        std::memcpy(static_hi_.data(), static_hi22, sizeof(static_hi_));
        std::memcpy(kp_.data(), kp22, sizeof(kp_));
        std::memcpy(kd_.data(), kd22, sizeof(kd_));
        std::memcpy(eff_.data(), eff22, sizeof(eff_));

        // Reset runtime state cleanly
        {
            std::lock_guard<std::mutex> lk(mtx_);
            has_imu_ = false;
            has_joint_ = false;
            has_desired_ = false;
            has_target_ = false;
            sent_active_ = false;
            watchdog_tripped_ = false;
            mode_name_ = "stand_hold";
            active_ramp_steps_ = 10;
            substep_ = 0;
            slot_cached_ = false;
            joint_stamp_ns_ = 0;
            last_cmd_stamp_ns_ = 0;
            imu_rx_ns_ = 0;
            joint_rx_ns_ = 0;
            target_rx_ns_ = 0;
            cmd_seq_ = 0;
        }
        state_cnt_.store(0);
        cmd_cnt_.store(0);
        damp_cnt_.store(0);
        imu_rx_cnt_.store(0);
        joint_rx_cnt_.store(0);
        pd_oob_cnt_.store(0);
        stop_code_.store(0);
        infeasible_joint_.store(-1);
        max_imu_age_us_.store(0);
        max_joint_age_us_.store(0);
        stopping_.store(false);

        if (!log_dir_.empty()) {
            std::string sp = log_dir_ + "/state_500hz.jsonl";
            state_fp_ = std::fopen(sp.c_str(), "w");
            if (state_fp_) {
                std::setvbuf(state_fp_, state_buf_.data(), _IOFBF, state_buf_.size());
            }
            std::string cp = log_dir_ + "/command_500hz.jsonl";
            cmd_fp_ = std::fopen(cp.c_str(), "w");
            if (cmd_fp_) {
                std::setvbuf(cmd_fp_, cmd_buf_.data(), _IOFBF, cmd_buf_.size());
            }
        }
        {
            std::lock_guard<std::mutex> lk(log_mtx_);
            state_log_q_.clear();
            cmd_log_q_.clear();
            state_log_q_.reserve(4096);
            cmd_log_q_.reserve(4096);
            log_stop_ = false;
        }

        if (!rclcpp::ok()) {
            rclcpp::InitOptions opts;
            opts.shutdown_on_signal = false;
            rclcpp::init(0, nullptr, opts);
        }

        node_ = std::make_shared<rclcpp::Node>("q1_yq52_hal_cpp");
        auto qos_sub = rclcpp::QoS(rclcpp::KeepLast(20)).best_effort().durability_volatile();
        auto qos_pub = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().durability_volatile();

        imu_sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
            "/aima/hal/imu/state", qos_sub,
            [this](const sensor_msgs::msg::Imu::SharedPtr msg) { on_imu(msg); });
        joint_sub_ = node_->create_subscription<aimdk_msgs::msg::JointStateArray>(
            "/aima/hal/joint/state", qos_sub,
            [this](const aimdk_msgs::msg::JointStateArray::SharedPtr msg) { on_joint(msg); });

        if (!readonly_) {
            cmd_pub_ = node_->create_publisher<aimdk_msgs::msg::JointCommandArray>(
                "/aima/hal/joint/command", qos_pub);
            cmd_msg_.joints.resize(N_JOINTS);
            for (int j = 0; j < N_JOINTS; ++j) {
                cmd_msg_.joints[j].name = kJointNames[j];
                cmd_msg_.joints[j].velocity = 0.0;
                cmd_msg_.joints[j].effort = 0.0;
            }
        } else {
            cmd_pub_.reset();
        }

        executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
        executor_->add_node(node_);

        running_.store(true);
        if (state_fp_ || cmd_fp_) {
            log_thread_ = std::thread([this]() { log_loop(); });
        }
        ros_thread_ = std::thread([this]() {
            configure_thread(6, 65);
            executor_->spin();
        });
        rt_thread_ = std::thread([this]() { rt_loop(); });
        return 0;
    }

    int get_snapshot(float* out_R9, float* out_omega3,
                     float* out_q22, float* out_qd22, float* out_effort22,
                     float* out_target22, int* out_has_target,
                     int64_t* out_stamp_ns, double* out_imu_age_s, double* out_joint_age_s) {
        const int64_t now = steady_now_ns();
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_imu_ || !has_joint_) {
            *out_imu_age_s = 1e9;
            *out_joint_age_s = 1e9;
            *out_has_target = 0;
            *out_stamp_ns = 0;
            return 0;
        }
        const double imu_age = static_cast<double>(now - imu_rx_ns_) * 1e-9;
        const double joint_age = static_cast<double>(now - joint_rx_ns_) * 1e-9;
        std::memcpy(out_R9, imu_R_.data(), sizeof(imu_R_));
        std::memcpy(out_omega3, imu_omega_.data(), sizeof(imu_omega_));
        std::memcpy(out_q22, q_.data(), sizeof(q_));
        std::memcpy(out_qd22, qd_.data(), sizeof(qd_));
        std::memcpy(out_effort22, effort_.data(), sizeof(effort_));
        *out_has_target = has_target_ ? 1 : 0;
        if (has_target_) {
            std::memcpy(out_target22, target_.data(), sizeof(target_));
        }
        *out_stamp_ns = joint_stamp_ns_;
        *out_imu_age_s = imu_age;
        *out_joint_age_s = joint_age;
        return (joint_stamp_ns_ > 0 && imu_age <= FEEDBACK_STALE_S && joint_age <= FEEDBACK_STALE_S) ? 1 : 0;
    }

    int set_target(const float* desired22, int active_ramp_steps, const char* mode_name) {
        const int64_t rx = steady_now_ns();
        std::lock_guard<std::mutex> lk(mtx_);
        if (!has_target_) {
            if (has_joint_) {
                target_ = q_;
            } else {
                std::memcpy(target_.data(), desired22, sizeof(target_));
            }
            has_target_ = true;
        }
        ramp_start_ = target_;
        std::memcpy(desired_.data(), desired22, sizeof(desired_));
        has_desired_ = true;
        target_rx_ns_ = rx;
        substep_ = 0;
        active_ramp_steps_ = std::clamp(active_ramp_steps, 1, 10);
        if (mode_name) mode_name_ = mode_name;
        return 0;
    }

    void get_stats(int64_t* state_cnt, int64_t* cmd_cnt, int64_t* damp_cnt,
                   int64_t* imu_rx, int64_t* joint_rx, int* watchdog_tripped, int* pd_oob_cnt) {
        *state_cnt = state_cnt_.load();
        *cmd_cnt = cmd_cnt_.load();
        *damp_cnt = damp_cnt_.load();
        *imu_rx = imu_rx_cnt_.load();
        *joint_rx = joint_rx_cnt_.load();
        *watchdog_tripped = watchdog_tripped_ ? 1 : 0;
        *pd_oob_cnt = pd_oob_cnt_.load();
    }

    void get_diag(int* stop_code, int* infeasible_joint, int* max_imu_age_us, int* max_joint_age_us) {
        *stop_code = stop_code_.load();
        *infeasible_joint = infeasible_joint_.load();
        *max_imu_age_us = max_imu_age_us_.load();
        *max_joint_age_us = max_joint_age_us_.load();
    }

    void get_trigger(float* values, int* substep) {
        std::lock_guard<std::mutex> lk(mtx_);
        std::copy(trigger_.begin(), trigger_.end(), values);
        *substep = trigger_substep_;
    }

    void damp_and_stop() {
        if (!running_.exchange(false)) return;
        stopping_.store(true);
        if (rt_thread_.joinable()) rt_thread_.join();

        send_damping_locked();

        if (executor_) executor_->cancel();
        if (ros_thread_.joinable()) ros_thread_.join();

        imu_sub_.reset();
        joint_sub_.reset();
        cmd_pub_.reset();
        executor_.reset();
        node_.reset();
        if (rclcpp::ok()) {
            rclcpp::shutdown();
        }
        if (log_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(log_mtx_);
                log_stop_ = true;
            }
            log_cv_.notify_one();
            log_thread_.join();
        }
        if (state_fp_) {
            std::fflush(state_fp_);
            std::fclose(state_fp_);
            state_fp_ = nullptr;
        }
        if (cmd_fp_) {
            std::fflush(cmd_fp_);
            std::fclose(cmd_fp_);
            cmd_fp_ = nullptr;
        }
    }

private:
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
        const double ox = msg->orientation.x;
        const double oy = msg->orientation.y;
        const double oz = msg->orientation.z;
        const double ow = msg->orientation.w;
        const double norm = std::sqrt(ox * ox + oy * oy + oz * oz + ow * ow);
        const float wx = static_cast<float>(msg->angular_velocity.x);
        const float wy = static_cast<float>(msg->angular_velocity.y);
        const float wz = static_cast<float>(msg->angular_velocity.z);
        if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) || !std::isfinite(ow) ||
            !std::isfinite(norm) || std::fabs(norm - 1.0) > 0.02 ||
            !std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) {
            return;
        }
        const double inv = 1.0 / norm;
        const double x = ox * inv, y = oy * inv, z = oz * inv, w = ow * inv;
        std::array<float, 9> R = {
            static_cast<float>(1.0 - 2.0 * (y * y + z * z)),
            static_cast<float>(2.0 * (x * y - z * w)),
            static_cast<float>(2.0 * (x * z + y * w)),
            static_cast<float>(2.0 * (x * y + z * w)),
            static_cast<float>(1.0 - 2.0 * (x * x + z * z)),
            static_cast<float>(2.0 * (y * z - x * w)),
            static_cast<float>(2.0 * (x * z - y * w)),
            static_cast<float>(2.0 * (y * z + x * w)),
            static_cast<float>(1.0 - 2.0 * (x * x + y * y)),
        };
        const int64_t rx = steady_now_ns();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            imu_R_ = R;
            imu_omega_ = {wx, wy, wz};
            imu_rx_ns_ = rx;
            has_imu_ = true;
        }
        imu_rx_cnt_.fetch_add(1, std::memory_order_relaxed);
    }

    bool build_slot_map(const aimdk_msgs::msg::JointStateArray& msg,
                        std::array<int, N_JOINTS>& out_map) const {
        if (msg.joints.size() != N_JOINTS) return false;
        if (slot_cached_) {
            bool match = true;
            for (int j = 0; j < N_JOINTS; ++j) {
                if (msg.joints[slot_map_[j]].name != kJointNames[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                out_map = slot_map_;
                return true;
            }
        }
        for (int j = 0; j < N_JOINTS; ++j) {
            int found = -1;
            for (int k = 0; k < N_JOINTS; ++k) {
                if (msg.joints[k].name == kJointNames[j]) {
                    found = k;
                    break;
                }
            }
            if (found < 0) return false;
            out_map[j] = found;
        }
        return true;
    }

    void on_joint(const aimdk_msgs::msg::JointStateArray::SharedPtr msg) {
        const int64_t stamp_ns =
            static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
            static_cast<int64_t>(msg->header.stamp.nanosec);
        if (stamp_ns <= 0 || msg->joints.size() != N_JOINTS) return;

        std::array<int, N_JOINTS> next_map{};
        std::array<float, N_JOINTS> q_tmp, qd_tmp, eff_tmp;
        const int64_t rx = steady_now_ns();
        std::lock_guard<std::mutex> lk(mtx_);
        if (!build_slot_map(*msg, next_map)) return;
        for (int j = 0; j < N_JOINTS; ++j) {
            const auto& js = msg->joints[next_map[j]];
            float pj = static_cast<float>(js.position);
            float vj = static_cast<float>(js.velocity);
            float ej = static_cast<float>(js.effort);
            if (!std::isfinite(pj) || !std::isfinite(vj)) return;
            q_tmp[j] = pj;
            qd_tmp[j] = vj;
            eff_tmp[j] = ej;
        }
        slot_map_ = next_map;
        slot_cached_ = true;
        q_ = q_tmp;
        qd_ = qd_tmp;
        effort_ = eff_tmp;
        joint_stamp_ns_ = stamp_ns;
        joint_frame_id_ = msg->header.frame_id;
        joint_meas_stamp_ = msg->header.meas_stamp;
        joint_seq_ = msg->header.sequence;
        joint_rx_ns_ = rx;
        has_joint_ = true;
        joint_rx_cnt_.fetch_add(1, std::memory_order_relaxed);
    }

    void publish_msg_locked(const std::array<float, N_JOINTS>& tgt,
                            const float* kp_arr, const float* kd_arr,
                            int64_t stamp_ns, bool damping) {
        if (readonly_ || !cmd_pub_ || !slot_cached_ || !node_) return;
        cmd_msg_.header.stamp = node_->now();
        cmd_msg_.header.frame_id = joint_frame_id_;
        cmd_msg_.header.meas_stamp = joint_meas_stamp_;
        cmd_msg_.header.sequence = static_cast<uint32_t>(cmd_seq_++);
        for (int j = 0; j < N_JOINTS; ++j) {
            const int hal_idx = slot_map_[j];
            cmd_msg_.joints[hal_idx].name = kJointNames[j];
            cmd_msg_.joints[hal_idx].position = static_cast<double>(tgt[j]);
            cmd_msg_.joints[hal_idx].velocity = 0.0;
            cmd_msg_.joints[hal_idx].effort = 0.0;
            cmd_msg_.joints[hal_idx].stiffness = static_cast<double>(kp_arr[j]);
            cmd_msg_.joints[hal_idx].damping = static_cast<double>(kd_arr[j]);
        }
        cmd_pub_->publish(cmd_msg_);
        if (damping) {
            damp_cnt_.fetch_add(1, std::memory_order_relaxed);
        } else {
            sent_active_ = true;
            cmd_cnt_.fetch_add(1, std::memory_order_relaxed);
        }
        if (cmd_fp_) {
            enqueue_cmd_log(steady_now_ns(), stamp_ns, cmd_msg_.header.sequence,
                            damping ? "damping" : mode_name_.c_str());
        }
    }

    void send_damping_locked() {
        if (readonly_ || !cmd_pub_) return;
        std::array<float, N_JOINTS> tgt{};
        int64_t base_stamp = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!sent_active_) return;
            sent_active_ = false;
            tgt = has_target_ ? target_ : q_;
            base_stamp = joint_stamp_ns_;
        }
        float z_kp[N_JOINTS]{};
        float d_kd[N_JOINTS];
        std::fill(std::begin(d_kd), std::end(d_kd), 5.0f);
        for (int i = 0; i < 5; ++i) {
            if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::lock_guard<std::mutex> lk(mtx_);
            const int64_t stamp = std::max(base_stamp, last_cmd_stamp_ns_ + 1);
            last_cmd_stamp_ns_ = stamp;
            publish_msg_locked(tgt, z_kp, d_kd, stamp, true);
        }
    }

    void rt_loop() {
        configure_thread(5, 70);
        const auto period = std::chrono::microseconds(2000);
        auto next_send = std::chrono::steady_clock::now() + period;

        while (!stopping_.load()) {
            std::this_thread::sleep_until(next_send);
            if (stopping_.load()) break;

            const auto now_tp = std::chrono::steady_clock::now();
            next_send += period;
            if (next_send - now_tp < std::chrono::microseconds(1000)) {
                next_send = now_tp + period;
            }

            const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                now_tp.time_since_epoch()).count();
            bool trigger_watchdog = false;
            bool log_state = false;
            int64_t log_stamp_ns = 0;
            char log_mode[24]{};

            {
                std::lock_guard<std::mutex> lk(mtx_);
                const double imu_age = has_imu_ ? static_cast<double>(now_ns - imu_rx_ns_) * 1e-9 : 1e9;
                const double joint_age = has_joint_ ? static_cast<double>(now_ns - joint_rx_ns_) * 1e-9 : 1e9;
                if (has_desired_ && has_imu_ && has_joint_) {
                    update_max(max_imu_age_us_, static_cast<int>(imu_age * 1e6));
                    update_max(max_joint_age_us_, static_cast<int>(joint_age * 1e6));
                }
                const bool valid = has_imu_ && has_joint_ && joint_stamp_ns_ > 0 &&
                                   imu_age <= FEEDBACK_STALE_S && joint_age <= FEEDBACK_STALE_S;
                if (!valid) {
                    if (sent_active_ && !watchdog_tripped_ && !readonly_) {
                        watchdog_tripped_ = true;
                        stop_code_.store(1, std::memory_order_relaxed);
                        trigger_watchdog = true;
                    }
                } else {
                    if (state_fp_) {
                        log_state = true;
                        log_stamp_ns = joint_stamp_ns_;
                        copy_mode(log_mode, mode_name_.c_str());
                    }
                    state_cnt_.fetch_add(1, std::memory_order_relaxed);

                    if (has_desired_ && !watchdog_tripped_) {
                        const double target_age = static_cast<double>(now_ns - target_rx_ns_) * 1e-9;
                        if (sent_active_ && !readonly_ && target_age > TARGET_STALE_S) {
                            watchdog_tripped_ = true;
                            stop_code_.store(3, std::memory_order_relaxed);
                            trigger_watchdog = true;
                        } else {
                            substep_ = std::min(active_ramp_steps_, substep_ + 1);
                            const float alpha = static_cast<float>(substep_) / static_cast<float>(active_ramp_steps_);
                            std::array<float, N_JOINTS> next_tgt{};
                            bool finite_ok = true;
                            bool feasible_ok = true;
                            int bad_j = -1;
                            for (int j = 0; j < N_JOINTS; ++j) {
                                const float ramp = (1.0f - alpha) * ramp_start_[j] + alpha * desired_[j];
                                const float kin_lo = std::max(static_lo_[j], target_[j] - 0.20f);
                                const float kin_hi = std::min(static_hi_[j], target_[j] + 0.20f);
                                if (!std::isfinite(ramp) || kin_lo > kin_hi) {
                                    feasible_ok = false;
                                    finite_ok = std::isfinite(ramp);
                                    // Capture genuinely broken/non-finite kinematic state.
                                    trigger_ = {q_[j], qd_[j], target_[j], ramp, kin_lo, kin_hi};
                                    trigger_substep_ = substep_;
                                    bad_j = j;
                                    break;
                                }
                                const float center = q_[j] + (kd_[j] / kp_[j]) * qd_[j];
                                const float radius = (eff_[j] - 3e-5f) / kp_[j];
                                const float lo = std::max(kin_lo, center - radius);
                                const float hi = std::min(kin_hi, center + radius);
                                // Match yq50_bridge.py & v5.2 priority fallback on transient landing/rebound qd spikes:
                                // preserve kinematic slew/envelope safety while minimizing PD torque instead of hard-killing.
                                next_tgt[j] = (lo <= hi) ? std::clamp(ramp, lo, hi) : std::clamp(center, kin_lo, kin_hi);
                                const float tau = std::fabs(kp_[j] * (next_tgt[j] - q_[j]) - kd_[j] * qd_[j]);
                                if (tau > eff_[j] + 1e-3f) {
                                    pd_oob_cnt_.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (finite_ok && feasible_ok) {
                                target_ = next_tgt;
                                has_target_ = true;
                                if (!readonly_) {
                                    const int64_t stamp = std::max(joint_stamp_ns_, last_cmd_stamp_ns_ + 1);
                                    last_cmd_stamp_ns_ = stamp;
                                    publish_msg_locked(target_, kp_.data(), kd_.data(), stamp, false);
                                }
                            } else if (!readonly_ && sent_active_) {
                                infeasible_joint_.store(bad_j, std::memory_order_relaxed);
                                stop_code_.store(2, std::memory_order_release);
                                watchdog_tripped_ = true;
                                trigger_watchdog = true;
                            }
                        }
                    }
                }
            }

            if (log_state) {
                enqueue_state_log(now_ns, log_stamp_ns, log_mode);
            }

            if (trigger_watchdog) {
                send_damping_locked();
            }
        }
    }

    void enqueue_state_log(int64_t now_ns, int64_t stamp_ns, const char* mode) {
        StateLogEntry entry{now_ns, stamp_ns, {}};
        copy_mode(entry.mode, mode);
        std::lock_guard<std::mutex> lk(log_mtx_);
        state_log_q_.push_back(entry);
    }

    void enqueue_cmd_log(int64_t send_ns, int64_t stamp_ns, uint32_t seq, const char* mode) {
        CmdLogEntry entry{send_ns, stamp_ns, seq, {}};
        copy_mode(entry.mode, mode);
        std::lock_guard<std::mutex> lk(log_mtx_);
        cmd_log_q_.push_back(entry);
    }

    void log_loop() {
        configure_thread(3, 0);
        std::vector<StateLogEntry> s_batch;
        std::vector<CmdLogEntry> c_batch;
        s_batch.reserve(4096);
        c_batch.reserve(4096);
        while (true) {
            bool done = false;
            {
                std::unique_lock<std::mutex> lk(log_mtx_);
                log_cv_.wait_for(lk, std::chrono::milliseconds(50), [this]() {
                    return log_stop_ || !state_log_q_.empty() || !cmd_log_q_.empty();
                });
                s_batch.swap(state_log_q_);
                c_batch.swap(cmd_log_q_);
                done = log_stop_ && state_log_q_.empty() && cmd_log_q_.empty();
            }
            if (state_fp_ && !s_batch.empty()) {
                for (const auto& e : s_batch) {
                    std::fprintf(
                        state_fp_,
                        "{\"sample_monotonic_ns\":%lld,\"hal_stamp_ns\":%lld,\"mode\":\"%s\"}\n",
                        static_cast<long long>(e.now_ns),
                        static_cast<long long>(e.stamp_ns),
                        e.mode);
                }
            }
            if (cmd_fp_ && !c_batch.empty()) {
                for (const auto& e : c_batch) {
                    std::fprintf(
                        cmd_fp_,
                        "{\"send_monotonic_ns\":%lld,\"hal_stamp_ns\":%lld,\"sequence\":%u,\"mode\":\"%s\"}\n",
                        static_cast<long long>(e.send_ns),
                        static_cast<long long>(e.stamp_ns),
                        e.seq,
                        e.mode);
                }
            }
            s_batch.clear();
            c_batch.clear();
            if (done) break;
        }
        if (state_fp_) std::fflush(state_fp_);
        if (cmd_fp_) std::fflush(cmd_fp_);
    }

    std::atomic<bool> running_{false};
    std::atomic<bool> stopping_{false};
    bool readonly_{true};
    std::string log_dir_;

    std::array<float, N_JOINTS> static_lo_{};
    std::array<float, N_JOINTS> static_hi_{};
    std::array<float, N_JOINTS> kp_{};
    std::array<float, N_JOINTS> kd_{};
    std::array<float, N_JOINTS> eff_{};

    std::mutex mtx_;
    bool has_imu_{false};
    bool has_joint_{false};
    bool has_desired_{false};
    bool has_target_{false};
    bool sent_active_{false};
    std::atomic<bool> watchdog_tripped_{false};
    bool slot_cached_{false};
    std::array<int, N_JOINTS> slot_map_{};

    std::array<float, 9> imu_R_{};
    std::array<float, 3> imu_omega_{};
    int64_t imu_rx_ns_{0};

    std::array<float, N_JOINTS> q_{};
    std::array<float, N_JOINTS> qd_{};
    std::array<float, N_JOINTS> effort_{};
    int64_t joint_stamp_ns_{0};
    int64_t joint_rx_ns_{0};
    int64_t target_rx_ns_{0};
    std::string joint_frame_id_;
    builtin_interfaces::msg::Time joint_meas_stamp_;
    uint32_t joint_seq_{0};

    std::array<float, N_JOINTS> ramp_start_{};
    std::array<float, N_JOINTS> desired_{};
    std::array<float, N_JOINTS> target_{};
    int active_ramp_steps_{10};
    int substep_{0};
    std::string mode_name_{"stand_hold"};
    int64_t last_cmd_stamp_ns_{0};
    uint64_t cmd_seq_{0};

    std::atomic<int64_t> state_cnt_{0};
    std::atomic<int64_t> cmd_cnt_{0};
    std::atomic<int64_t> damp_cnt_{0};
    std::atomic<int64_t> imu_rx_cnt_{0};
    std::atomic<int64_t> joint_rx_cnt_{0};
    std::atomic<int> pd_oob_cnt_{0};
    std::atomic<int> stop_code_{0};
    std::atomic<int> infeasible_joint_{-1};
    std::array<float, 6> trigger_{};
    int trigger_substep_{0};
    std::atomic<int> max_imu_age_us_{0};
    std::atomic<int> max_joint_age_us_{0};

    FILE* state_fp_{nullptr};
    FILE* cmd_fp_{nullptr};
    std::array<char, 65536> state_buf_{};
    std::array<char, 65536> cmd_buf_{};
    std::mutex log_mtx_;
    std::condition_variable log_cv_;
    bool log_stop_{false};
    std::vector<StateLogEntry> state_log_q_;
    std::vector<CmdLogEntry> cmd_log_q_;
    std::thread log_thread_;

    rclcpp::Node::SharedPtr node_;
    rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<aimdk_msgs::msg::JointStateArray>::SharedPtr joint_sub_;
    rclcpp::Publisher<aimdk_msgs::msg::JointCommandArray>::SharedPtr cmd_pub_;
    aimdk_msgs::msg::JointCommandArray cmd_msg_;
    std::thread ros_thread_;
    std::thread rt_thread_;
};

static Yq52HalEngine G_HAL;

}  // namespace

extern "C" {

int yq52_hal_start(
    int readonly,
    const char* log_dir,
    const float* static_lo22,
    const float* static_hi22,
    const float* kp22,
    const float* kd22,
    const float* eff22) {
    return G_HAL.start(readonly, log_dir, static_lo22, static_hi22, kp22, kd22, eff22);
}

int yq52_hal_get_snapshot(
    float* out_R9,
    float* out_omega3,
    float* out_q22,
    float* out_qd22,
    float* out_effort22,
    float* out_target22,
    int* out_has_target,
    int64_t* out_stamp_ns,
    double* out_imu_age_s,
    double* out_joint_age_s) {
    return G_HAL.get_snapshot(
        out_R9, out_omega3, out_q22, out_qd22, out_effort22,
        out_target22, out_has_target, out_stamp_ns, out_imu_age_s, out_joint_age_s);
}

int yq52_hal_set_target(const float* desired22, int active_ramp_steps, const char* mode_name) {
    return G_HAL.set_target(desired22, active_ramp_steps, mode_name);
}

void yq52_hal_get_stats(
    int64_t* state_cnt,
    int64_t* cmd_cnt,
    int64_t* damp_cnt,
    int64_t* imu_rx,
    int64_t* joint_rx,
    int* watchdog_tripped,
    int* pd_oob_cnt) {
    G_HAL.get_stats(state_cnt, cmd_cnt, damp_cnt, imu_rx, joint_rx, watchdog_tripped, pd_oob_cnt);
}

void yq52_hal_get_diag(
    int* stop_code,
    int* infeasible_joint,
    int* max_imu_age_us,
    int* max_joint_age_us) {
    G_HAL.get_diag(stop_code, infeasible_joint, max_imu_age_us, max_joint_age_us);
}

void yq52_hal_get_trigger(float* values, int* substep) {
    G_HAL.get_trigger(values, substep);
}

void yq52_hal_damp_and_stop() {
    G_HAL.damp_and_stop();
}

}  // extern "C"
