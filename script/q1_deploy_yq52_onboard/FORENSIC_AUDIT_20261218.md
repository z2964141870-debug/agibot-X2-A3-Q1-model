# Q1 forensic audit — December 18, 2026

**The strongest finding is that Q1 has a genuine 4–5.5 Hz closed-loop oscillation that can occur with a completely stationary reference, even before PICO engagement.** The foot-closing problem also has a measurable upstream component. In several walking sequences, the projected reference itself requests a significantly bent trailing knee after the feet have nearly aligned.

I inspected all four runs, the deployment source, the historical candidate bundles, historical telemetry, and all eight ONNX models. All Python computations used `CUDA_VISIBLE_DEVICES=""`, CPU execution and disabled bytecode generation. No files or running processes were modified.

## 1. Attribution of the two physical symptoms

| Source | Symptom A — 低频抖动 | Symptom B — 收脚 |
|---|---|---|
| PICO / PC IK | Contributes reference disturbances. Oscillation also occurs independently of PICO. | **Strong evidence of upstream asymmetry.** Bent trailing-knee commands are already present in `reference_q`. |
| Policy | **Strong evidence of feedback sensitivity**, particularly angular velocity and velocity phase. | Substantial tracking delay and additional knee excursions. |
| INT8 | Measurable small-command noise. Insufficient to explain the large oscillations observed. | Weak evidence as a primary cause. |
| HAL / bridge | Variable ramp completion and clipping can amplify phase problems. The safety intersection directly explains the ankle shutdown mechanism. | Adds delay and occasionally substantially constrains knee correction. |
| PD gains | Identical to historical V7. Material differences from V5. | Potential dynamic contribution, without evidence of a V7-to-current gain regression. |

An exact causal percentage split between frontend, model and plant cannot be identified from these recordings. The controller and physical robot form a feedback loop, and several necessary signals were omitted from recording. The quantitative measurements below distinguish observed behavior from offline counterfactuals.

## 2. Symptom A — measured oscillation

### 2.1 All four physical walking recordings

I analyzed 38,995 recorded policy frames, including 13,583 `pico_tracker` frames. The statistics below use the twelve leg joints, exclude differences across mode boundaries and use the recorded 50 Hz policy timeline.

`Δref` is the RMS consecutive change of the projected reference. `Δraw` is the RMS change of `default_q + 0.5 × action`. `Δtarget` is the RMS change after the policy bridge. All three are in radians per policy tick.

| Run | Tracking frames | Δref | Δraw | Δtarget | Leg q̇ RMS, rad/s | Gyro RMS, rad/s | Gyro spectral peak ≥2 Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| 164810 S1 | 3,873 | .01532 | .04749 | .04523 | .779 | .530 | 5.5 Hz |
| 165742 S2 3090 | 1,403 | .02019 | .05860 | .05455 | .911 | .547 | 4.0 Hz |
| 170321 S2 A100 | 3,360 | .01139 | .03338 | .03153 | .550 | .393 | 4.5 Hz |
| 170537 S2 3090 | 4,947 | .01446 | .04275 | .03968 | .669 | .438 | 5.0 Hz |

The target changes approximately **2.7–3.0 times as much as the projected reference** during tracking. This ratio includes legitimate balance corrections and should not be interpreted as a pure noise gain.

The frequency separation is more informative. Using 100-sample Hann windows with 50% overlap, the 3–8 Hz RMS amplitudes were:

| Run | Reference, rad | Desired target, rad | Target/reference | Actual joint velocity, rad/s |
|---|---:|---:|---:|---:|
| 164810 | .01402 | .05707 | 4.07× | .475 |
| 165742 | .02452 | .06112 | 2.49× | .556 |
| 170321 | .01013 | .03830 | 3.78× | .372 |
| 170537 | .01482 | .04637 | 3.13× | .421 |

The physical oscillation is measurable in both inertial and joint feedback. It is especially pronounced in the frequency band where the policy sends much larger corrections than the reference trajectory contains.

### 2.2 Stationary-reference evidence isolates the feedback problem

I searched for the most active two-second windows within `stand_hold`, excluding stand startup and the first 0.5 seconds following mode changes.

| Run and policy steps | Maximum reference deviation from standing pose | Leg q̇ RMS | Gyro RMS | Δtarget RMS | Gyro peak |
|---|---:|---:|---:|---:|---:|
| 164810, 7925–8024 | 0 | 1.094 | .966 | .07414 | 5.0 Hz |
| 165742, 2420–2519 | 0 | 2.394 | 1.855 | .09278 | 4.0 Hz |
| 170321, 4859–4958 | 0 | .044 | .046 | .00250 | 4.0 Hz |
| 170537, 172–271 | 0 | 1.078 | .712 | .08717 | 4.5 Hz |

**Run 170537 is particularly useful.** Its first PICO engagement occurred at step 431. The 4.5 Hz oscillation at steps 172–271 occurred entirely before engagement.

During that interval, the individual joint target-change RMS values were:

| Joint | Δtarget RMS |
|---|---:|
| Left hip pitch | .10294 rad |
| Left knee | .10244 rad |
| Left ankle pitch | .10476 rad |
| Right hip pitch | .10490 rad |
| Right knee | .11467 rad |
| Right ankle pitch | .11815 rad |

The right ankle was receiving approximately **6.77° RMS change per 20 ms** despite a constant standing joint reference.

There is similar evidence inside tracking mode. In `170321`, steps 1632–1731, reference changes were only .00217 rad RMS, while target changes reached .04722 rad RMS. The 3–8 Hz reference amplitude was .00096 rad and target amplitude was .04517 rad, a 47× amplitude ratio.

These observations establish that PICO disturbances are unnecessary for generating the reported jitter. External support, ground contact and operator handling are unrecorded, so the initiating physical disturbance remains uncertain.

## 3. Run 165742 — `right_ankle_pitch_joint` shutdown

### 3.1 Event reconstruction

| Policy step | Time after hold request | Observation |
|---|---:|---|
| 3319 | 0.00 s | `stand requested -> stand_hold` |
| 3328 | 0.18 s | Reference reaches exact default standing joints |
| 3394–3418 | 1.50–1.98 s | Gyro RMS .0049 rad/s, leg q̇ RMS .0090 rad/s |
| 3444 | 2.50 s | Tilt 3.06° |
| 3469 | 3.00 s | Tilt 4.71° |
| 3484 | 3.30 s | Tilt 9.34° |
| 3494 | 3.50 s | Tilt 15.71° |
| 3506 | 3.74 s | Tilt 18.37° |
| 3521 | 4.04 s | Gyro magnitude 7.308 rad/s, tilt 17.29° |
| Last sample +17.43 ms | | First recorded damping command |

The reference had been completely stationary for **3.86 seconds** before the final policy sample. The robot briefly settled, then developed increasing tilt and oscillation.

The right ankle pitch sequence illustrates the escalating response.

| Step | Measured q | Measured q̇ | Raw request | Bridged target |
|---|---:|---:|---:|---:|
| 3507 | −.168 | 4.344 | .702 | .381 |
| 3511 | .298 | 2.835 | −.068 | .086 |
| 3513 | .249 | −3.260 | −.688 | −.225 |
| 3517 | −.154 | −2.747 | .278 | .032 |
| 3518 | −.158 | 1.678 | .868 | .232 |
| 3519 | −.110 | 3.744 | 1.066 | .432 |
| 3520 | −.015 | 5.443 | 1.013 | .632 |
| 3521 | .103 | 6.733 | .837 | .832 |

At steps 3518–3521, the target advances by exactly .20 rad per tick. The policy is demanding essentially the maximum allowable rate in response to already large physical motion.

### 3.2 Exact HAL failure condition

The actual C++ file is `onboard/code/yq52_hal_cpp.cpp`, lines 528–565. The `onboard/cpp/` path in the request does not exist in this checkout.

For right ankle pitch, joint index 10:

- `kp = 20`, `kd = 1`, `effort = 21 Nm`
- Static command interval approximately `[−1.3104, .96133]` rad
- Maximum change `.20 rad`

The 500 Hz sender computes

```text
c = q + 0.05 × qd
r = (21 − 0.00003) / 20
  = 1.0499985

lo = max(−1.3104, previous_target − 0.20, c − r)
hi = min( 0.96133, previous_target + 0.20, c + r)
```

It trips stop code 2 when `lo > hi` or the ramp request is nonfinite.

At the last recorded policy frame, `c = .43963 rad` and estimated PD torque using the desired target is approximately 7.84 Nm. That frame is feasible. The last normal command was recorded 13.91 ms after this sample, followed by damping at 17.43 ms.

The exact violating state belongs to the subsequent 500 Hz interval. Its q, q̇ and actual previous target were not recorded.

The summary independently confirms:

- `stop_code = 2`
- `infeasible_joint = 10`
- `pd_oob_cpp = 0`
- Maximum IMU/joint ages of 19.75/20.49 ms, below the 80 ms stale-feedback threshold
- Five damping commands

**Diagnosis:** the shutdown is the HAL safety response to an already developing instability. There is no evidence that an out-of-bounds PD command was published. Relaxing the effort limit or bypassing the intersection would remove protection without addressing the preceding oscillation.

## 4. ONNX replay — INT8, FP32, Stage 1 and Stage 2

### 4.1 Replay fidelity

All eight ONNX files matched their registry SHA-256 hashes. I used single-threaded CPU ORT and the supplied compiled kinematics/observation implementation.

The current recorder at `q1_onboard_yq52_bridge.py:755–776` saves q, q̇, angular velocity, IMU rotation, raw action, desired target and reference joints. It omits several actor inputs:

- The actual previous 500 Hz target returned by `hal.snapshot()`
- Reference root position and orientation
- Projected contacts, age and trust
- The full `goal610`, `feedback166` and `obs_history` tensors
- The internal accumulated CGFA XY error

`pico_tracker.jsonl` contains packet metadata only. Both 500 Hz files also contain only timing/mode metadata.

Consequently, exact walking-window reproduction is impossible from these artifacts. I reconstructed the missing pose fields using grounded FK and a standing root/contact approximation, and used the previous desired target as an approximation of the last sent target.

For validation, the first startup inference of every run reproduced the logged INT8 request to less than `5 × 10⁻⁸ rad RMS`. Standing windows also reproduce closely. Walking reconstruction has much larger uncertainty.

### 4.2 Paired precision comparisons

The following 13,233 tracking windows exclude the first 25 ticks after each engagement. INT8 and FP32 received identical reconstructed inputs. Differences use the 0.5 action scale and are expressed in joint-target radians.

| Run | Windows | INT8–FP32 MAE | RMS | P99 absolute | Maximum | INT8 replay vs logged RMS |
|---|---:|---:|---:|---:|---:|---:|
| 164810 S1 | 3,748 | .00383 | .00495 | .01446 | .02776 | .15072 |
| 165742 S2 3090 | 1,303 | .00248 | .00345 | .01145 | .02595 | .10161 |
| 170321 S2 A100 | 3,310 | .00215 | .00296 | .01011 | .02761 | .12459 |
| 170537 S2 3090 | 4,872 | .00315 | .00459 | .01598 | .04518 | .13404 |

The final column is important. These walking comparisons establish model precision sensitivity under reconstructed conditions. They cannot establish the exact error experienced on the robot.

The better-conditioned standing comparisons are considerably stronger evidence.

| Standing window | INT8 replay vs log RMS | INT8–FP32 RMS | INT8 Δrequest | FP32 Δrequest |
|---|---:|---:|---:|---:|
| 164810, 7925–8024 | .00234 | .00367 | .07910 | .07917 |
| 165742, 3422–3521 | .00509 | .00301 | .10337 | .10350 |
| 170321, 4859–4958 | .00082 | .00164 | .00251 | .00216 |
| 170537, 172–271 | .00442 | .00258 | .09240 | .09233 |

In the three strongly oscillating intervals, FP32 preserves essentially all of the observed command variation.

During the final 25 frames of `165742`, FP32 YQ50-3090 requested right ankle pitch ranging from **−.6895 to +1.0837 rad**. At the final frame, FP32 requested .84375 rad, compared with the logged .83692 rad.

INT8 does matter in quiet standing. For a separate set of 1,100 standing samples from `164810`, the INT8 leg-step RMS was .00167 rad versus .00080 rad for FP32. That is a plausible source of fine stationary vibration.

**Conclusion on quantization:** FP32 can reduce the small-command noise floor. The large 4–5.5 Hz instability and terminal ankle excursion survive FP32 replay.

### 4.3 Stage and checkpoint behavior

Using identical reconstructed states and references, the FP32 leg-request change RMS was:

| Input recording | YQ52 S1 | YQ50 3090 S2 | YQ50 A100 S2 | YQ51 A100 S1 |
|---|---:|---:|---:|---:|
| 164810 | .05333 | .05429 | .05508 | .06019 |
| 165742 | .05679 | .06390 | .05820 | .06801 |
| 170321 | .03389 | .03550 | .03284 | .03604 |
| 170537 | .04143 | .04475 | .04385 | .04693 |

On the final 100-frame standing disturbance of `165742`, the same comparison yields:

| FP32 model | Leg Δrequest RMS | Last 25-frame right ankle maximum |
|---|---:|---:|
| YQ52 S1 | .08243 | .78255 |
| YQ50 3090 S2 | .10350 | 1.08365 |
| YQ50 A100 S2 | .09069 | .89603 |

On these fixed states, the 3090 S2 checkpoint makes 25.6% larger consecutive corrections than YQ52 S1 and 14.1% larger corrections than the A100 S2 checkpoint.

The YQ52 S1 checkpoint also exhibits real standing oscillation. The data support a checkpoint-dependent sensitivity difference, while architecture, training lineage, normalization and stage are confounded. A universal Stage-2 regression cannot be inferred.

## 5. Policy gain on real q̇, ω and phase delay

`q1_onboard_policy.py:441–478` and `yq52_fast_math.cpp:406–419` directly insert measured velocities into the actor observation:

```text
obs[0:22]  = q − default_q
obs[22:44] = qd
obs[44:47] = omega_body
obs[47:50] = projected_gravity
obs[50:72] = previous_sent_action
```

Velocity and gyro also enter the foot kinematics and support-velocity estimator at `yq52_fast_math.cpp:447–560`. Their effects therefore propagate through both the observation history and `feedback166`.

### 5.1 Local sensitivity

I applied centered finite differences of ±.05 rad/s to the newest observation on 50 samples of the pre-PICO oscillation in `170537`, holding the remaining inputs fixed.

| FP32 model | ∂right knee target / ∂right knee q̇ | ∂right ankle target / ∂right ankle q̇ | ∂right ankle target / ∂pitch gyro |
|---|---:|---:|---:|
| YQ52 S1 | −.01496 | −.03375 | +.10295 |
| YQ50 3090 S2 | −.01856 | −.03820 | +.12417 |
| YQ50 A100 S2 | −.00871 | −.02404 | +.09116 |

These are median local derivatives in seconds, with output already converted into target radians.

For the 3090 S2 checkpoint, a 1 rad/s pitch-gyro perturbation corresponds locally to approximately **.124 rad of right ankle target change**, equivalent to 2.48 Nm of proportional torque before clipping. Its direct pitch-gyro sensitivity is approximately 36% higher than A100 S2 on these samples.

### 5.2 Causal filtering and delay counterfactuals

I recomputed the observation history and velocity-dependent feedback using

```text
x_filtered[t] = α × x[t] + (1 − α) × x_filtered[t−1]
```

The following are FP32 leg Δrequest RMS values for fixed recorded states. The previous-action history was held to the recorded approximation. These are open-loop sensitivity tests.

| Input modification | 170537 standing oscillation | 165742 final disturbance | 164810 standing oscillation |
|---|---:|---:|---:|
| Unmodified | .09233 | .10350 | .07917 |
| q̇ only, α=.5 | .09181 | .09644 | .07702 |
| ω only, α=.5 | .09471 | .10924 | .08649 |
| Both, α=.5 | .08496 | .09754 | .07582 |
| Both, α=.8 | .08889 | .10225 | .07771 |
| Both delayed one tick | .10318 | .10921 | .09798 |

Adding 20 ms of velocity/gyro delay increased command variation by **11.8%, 5.5% and 23.8%**, respectively. Filtering gyro alone increased variation in all three cases.

The two velocity pathways partially compensate for each other. Independently smoothing one channel can disturb this compensation.

At 5 Hz, one extra 20 ms delay contributes 36° of phase. A first-order EMA with α=.8 adds approximately 8° at 5 Hz, while α=.5 adds approximately 26°. This is a significant constraint on smoothing a balancing humanoid.

## 6. Symptom B — quantitative trailing-foot analysis

### 6.1 Fore–aft alignment and delay

I reconstructed ankle positions using the supplied Q1 FK implementation. For measured joints I used the recorded IMU orientation and removed yaw. For references, whose pelvis orientation was omitted, I used an upright-root approximation.

Define the sagittal separation as

```text
s = x_left_ankle − x_right_ankle
```

Positive `s` represents a left-leading stance. I estimated delay by maximizing within-segment cross-correlation.

| Run | Reference → measured sagittal separation | Correlation | Right knee reference → target | Right knee target → measured |
|---|---:|---:|---:|---:|
| 164810 | 180 ms | .978 | 120 ms | 80 ms |
| 165742 | 180 ms | .976 | 100 ms | 60 ms |
| 170321 | 160 ms | .950 | 80 ms | 60 ms |
| 170537 | 200 ms | .965 | 100 ms | 60 ms |

These are empirical phase delays relative to the already projected onboard reference. They exclude the preceding PICO acquisition, mapping and PC processing latency. Cross-correlation delays are descriptive and need not add exactly.

### 6.2 Twenty-two left-leading closing events

I selected transitions where the reference separation exceeded 85 mm within the previous second, crossed below 20 mm and remained within ±40 mm for the following 15 samples.

There were 22 qualifying events across the four recordings.

| Measurement | Median absolute value |
|---|---:|
| Peak preceding reference separation | 251.4 mm |
| Reference separation at closure | 16.0 mm |
| Actual separation at the same time | **165.5 mm** |
| Actual separation after measured phase compensation | 25.2 mm |
| Actual separation 280 ms later | 22.7 mm |
| Reference left/right knee asymmetry at closure | .158 rad |
| Phase-aligned actual knee asymmetry | .205 rad |

Most of the fore–aft alignment eventually occurs. The primary measurable problems are delayed closing and residual knee asymmetry. The recordings do not contain external foot tracking or ground reaction force, so actual foot dragging, sole slip and support-foot identity cannot be determined conclusively.

### 6.3 Strongest example — run 170537

The first five clearly identified right-foot closing events are particularly consistent.

| Closing step | Peak reference separation | Actual separation at closure | Reference right−left knee | Actual right−left knee 200 ms later |
|---|---:|---:|---:|---:|
| 613 | 337 mm | 194 mm | .335 rad | .305 rad |
| 764 | 246 mm | 176 mm | .361 rad | .287 rad |
| 1119 | 280 mm | 222 mm | .438 rad | .401 rad |
| 1324 | 234 mm | 160 mm | .352 rad | .388 rad |
| 1523 | 265 mm | 187 mm | .408 rad | .289 rad |
| **Mean** | **273 mm** | **188 mm** | **.379 rad** | **.334 rad** |

The average right-knee reference is .58824 rad at the closure instant. The average measured right knee 200 ms later is also .58824 rad to five decimal places.

This is compelling evidence that the reported bent trailing leg originates substantially in the upstream reference.

For step 1119 specifically:

- Projected left knee `.20898 rad`, right knee `.64707 rad`.
- The projected right knee is already **25.1° more flexed** than the left.
- At step 1129, measured knee asymmetry is .401 rad, approximately 23.0°.
- By step 1133 the fore–aft separation has reduced to approximately 3 mm absolute.
- At step 1160, the measured right knee remains around .346 rad and the left .228 rad. The reference still requests approximately .348 and .218 rad.

There is also downstream amplification. At step 1126, raw right-knee request was .8115 rad and the bridge constrained it to .6210 rad, a .1905 rad correction.

**Diagnosis:** the right foot can reach the intended fore–aft location while the upstream reference continues to command a bent right knee. Lag and policy corrections make the transition visibly worse.

## 7. Historical V5/V7 versus the current deployment

The root `code/` directory is an older common runtime. The historical session files and handoff documents identify the actual version-specific deployments under `verification/q1_deploy_v5_candidate_20261125/` and `verification/q1_deploy_fgp_v7_candidate_20261126/`.

I also compared the V7 candidate against the `q1_teleop_v7.2b_portable_20261127.tar.gz` archive in memory. The deployment config, V7 runtime, ROS bridge, PICO calibrator and common SMPL source were byte-identical for the files checked.

The available V5 historical policy recordings contain planner/startup activity. The V7 recordings identify `has_pico=false` and contain FGP SMPL tracking. Consequently the historical physical comparison is between different motion sources.

### 7.1 Frontend and policy differences

| Component | Historical V5/V7 | Current onboard |
|---|---|---|
| PICO input | Head and two controllers, `vr_3pt` | PICO reconstructed 24-body stream from user tracking setup |
| PICO calibration | 1.2 s sample averaging, head-relative yaw, torso and wrist scaling | Opening-frame waist/ankle orientation calibration, 1.2 s neutral acceptance gate |
| Lower-body command | Learned gait from three-point/stick or FGP `lower_gait` features | Explicit Q1 feasible joint projection and contact-conditioned reference |
| FGP smoothing | V7 pose 75 ms, joints 60 ms, velocity 100 ms | Critically damped human-pose filter, ωₙ=34 s⁻¹ |
| Ankle separation | V7 SMPL-space .26 m with .04 m soft region | Q1-space .120 m lateral separation minimum |
| Actor observation | V5 10×80, V7 10×78 | 10×72 plus `goal610` and `feedback166` |
| Recovery | Recovery V2 available and active in inspected V7 sessions | HAL watchdog and damping, `com_support_guard=false` in these sessions |
| Model files | Historical ordinary ONNX deployment | Dynamically quantized INT8 variants in all four runs |

The historical .26 m ankle setting acts in human SMPL space. Copying that value into Q1-space projection would be inappropriate.

Relevant historical source locations:

- `q1_pico_vr3pt.py:749–770, 827–858, 969–1019`
- `q1_fgp_smpl_v7.py:456–489, 573–593`
- V7 `config/q1_deploy_config.json:733–765`
- `q1_fgp_v7_runtime.py:206–239`

The V7 frontend applies tilt debias, stance-dependent velocity conditioning, deadbands of .035/.08 m/s, acceleration limit 6.5 m/s² and maximum yaw rate 1.6 rad/s. These operate on the motion source. The historical actor observations still contain measured q̇ and ω directly.

### 7.2 Exact gains and scaling

Each six-element leg array is ordered hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll. The right leg repeats the same values.

| Parameter | V5 | V7 FGP | Current |
|---|---|---|---|
| Leg kp | `[30,30,30,30,20,20]` | `[40,40,40,40,20,10]` | `[40,40,40,40,20,10]` |
| Leg kd | `[1.5,1.5,1.5,1.5,.8,.8]` | `[1,1,1,1,1,1]` | `[1,1,1,1,1,1]` |
| Waist kp/kd | `[80,30] / [3.5,1.5]` | `[80,80] / [2,2]` | `[80,80] / [2,2]` |
| Arm kp/kd | `20 / .8` | `80 / 2` | `80 / 2` |
| Leg action scale | `[.3,.3,.3,.3,.2625,.2625]` | `.5` | `.5` |

I verified these against the historical command logs and current `yq52_pure_np_frontend.py:86–120`, together with the C++ initialization at `q1_onboard_yq52_bridge.py:538–545`.

Relative to V5, current hip/knee stiffness increased 33.3% and damping decreased 33.3%. The ratio `kd/√kp`, a simple relative damping indicator for constant inertia, decreased approximately 42.3%.

Recomputing nominal PD torque on the same recorded states and desired targets gives:

| Run | Current leg torque RMS | V5-gain counterfactual | Reduction |
|---|---:|---:|---:|
| 164810 | 3.550 Nm | 2.994 Nm | 15.7% |
| 165742 | 3.759 Nm | 3.108 Nm | 17.3% |
| 170321 | 2.663 Nm | 2.265 Nm | 14.9% |
| 170537 | 3.443 Nm | 2.813 Nm | 18.3% |

These are static torque recomputations. They do not predict how the physically closed loop would respond to changing gains.

The historical V7 success substantially weakens the hypothesis that today's nominal PD values alone explain the regression.

### 7.3 Historical empirical comparison

Identical spectral analysis on historical V7 `human_smpl` teleoperation windows with zero recovery gate gives:

| V7 run | Frames | Δtarget RMS | Leg q̇ 3–8 Hz RMS | Gyro 3–8 Hz RMS |
|---|---:|---:|---:|---:|
| run05 | 2,158 | .05412 | .369 | .281 |
| run07 | 18,530 | .04473 | .419 | .303 |
| run09 | 9,251 | .03429 | .294 | .224 |
| run11 | 3,037 | .03752 | .320 | .239 |
| run12 | 1,430 | .02229 | .179 | .121 |

Historical recordings also contain considerable motion in the 3–8 Hz band. The older system was not uniformly free of such motion in telemetry.

The current `165742` leg-velocity amplitude in this band is .556 rad/s, exceeding all five historical examples. `170537` is close to historical run07. The motion sequences and source modalities differ, so these aggregate comparisons cannot independently demonstrate a regression under matched gait conditions.

## 8. Deployment and 500 Hz timing

### 8.1 Packet and execution timing

| Run | PICO arrival p99 | Arrival gaps >30 ms | Repeated leg reference frames | ORT p99 | Total policy p99 | HAL send interval p99 / max |
|---|---:|---:|---:|---:|---:|---:|
| 164810 | 23.73 ms | 6 | .31% | 3.59 ms | 7.09 ms | 3.97 / 13.47 ms |
| 165742 | 25.25 ms | 8 | 1.72% | 3.15 ms | 6.74 ms | 4.35 / 22.79 ms |
| 170321 | 23.66 ms | 3 | .36% | 2.98 ms | 6.50 ms | 4.09 / 22.45 ms |
| 170537 | 24.75 ms | 5 | .93% | 3.04 ms | 6.48 ms | 4.03 / 21.75 ms |

All within-tracking received sequence differences were exactly one. No recorded tracking policy frame had `pico_fresh=false`.

`165742` contains a 94.7 ms arrival interval and a 99.3 ms PC transmission interval, showing a real PC-side interruption. Such gaps contribute transient disturbances. They cannot account for the much later stationary-reference shutdown.

The PC and robot use different monotonic clocks. Direct subtraction of `pc_tx_ns` from robot arrival timestamps would produce meaningless absolute one-way latency.

### 8.2 Command interpolation

Historical root bridge `code/q1_ros2_lowlevel_bridge.py:738–753` and the V5 candidate use a .20 rad sender increment bound. V7 adds a variable-length linear ramp at `q1_ros2_lowlevel_bridge.py:1233–1242, 1343–1345` with a nominal maximum of ten substeps.

Current `q1_onboard_yq52_bridge.py:747–754` computes

```text
N = clip(ceil((next_policy_deadline − finished_time) / .002), 1, 10)
```

The current HAL then executes

```text
alpha = min(substep / N, 1)
ramp = (1 − alpha) × ramp_start + alpha × desired
```

and projects this through the live torque, static and slew intersection every 2 ms.

Across tracking, the median commanded ramp is eight substeps. Most are eight or nine. The estimated midpoint of the ramp occurs approximately 11–12 ms after the policy sample, including inference time.

The recorded timing indicates that approximately 39–41% of intervals contain fewer send records than the requested ramp length between estimated publication and the next policy snapshot. Allowing ±.4 ms timestamp uncertainty reduces this estimate to approximately 15–20%. The actual ramp position is absent, so these are timing-risk estimates.

There is no additional continuous actor-output EMA in either the current implementation or the inspected historical actor runtimes. The `ema` model suffix denotes checkpoint averaging.

### 8.3 How much work the bridge is doing

| Run | Leg joint samples changed by bridge | Frames with at least one changed leg joint | Largest correction |
|---|---:|---:|---:|
| 164810 | 1.16% | 7.69% | .342 rad |
| 165742 | 1.87% | 13.04% | .411 rad |
| 170321 | .45% | 3.21% | .731 rad |
| 170537 | .85% | 5.86% | .566 rad |

The bridge generally reduces command variation by about 5–7% during tracking. It intervenes strongly in individual events, particularly the terminal disturbance in `165742`.

All four summaries report `pd_oob_cpp=0`. The other three runs report `signal_2` together with HAL `policy_stale`. Those shutdown diagnostics should be distinguished from the explicit joint infeasibility in `165742`.

## 9. Concrete implementation-level micro-tuning

These are numerical candidates for offline evaluation. They have not been applied or physically validated.

### 9.1 Preserve synchronization between q̇ and ω

**Location:** `q1_onboard_policy.py:441–465`.

The least intrusive tested paired smoothing is

```python
qd_obs = 0.8 * fb.qd + 0.2 * qd_obs_prev
omega_obs = 0.8 * fb.omega + 0.2 * omega_obs_prev
```

Initialize both from the first valid sample. Feed the paired filtered observations through the actor preprocessing together. Retain unfiltered physical q̇ for torque protection and the HAL feasibility check.

The α=.8 counterfactual reduced the strong standing-window request RMS by approximately 1.2–3.7%, with much less phase penalty than α=.5. Gyro-only smoothing performed worse empirically.

### 9.2 Mild output filtering before safety projection

**Location:** `q1_onboard_policy.py:475–489`, immediately before `fast.apply_bridge`.

A candidate filter is

```text
u_req = default_q + 0.5 × clip(action, −4, 4)
u_filtered[t] = .8 × u_req[t] + .2 × u_filtered[t−1]
```

Keep previous-action feedback derived from the actual sent target. Preserve the existing post-filter safety projection.

On recorded walking requests, applying α=.8 and recomputing the bridge with the previous desired target approximation produced:

| Run | Recorded Δtarget | Filtered approximation | Reduction |
|---|---:|---:|---:|
| 164810 | .04523 | .04131 | 8.7% |
| 165742 | .05455 | .04921 | 9.8% |
| 170321 | .03153 | .02836 | 10.1% |
| 170537 | .03968 | .03592 | 9.5% |

This demonstrates attenuation of the recorded command sequence. Closed-loop stability remains unverified, and added delay is a particular concern for 收脚.

### 9.3 Correct the frontend contact selection weakness

**Location:** `yq52_pure_np_frontend.py:2955–2965`.

The existing code uses

```python
c = int(np.lexsort((clearance, travel))[0])
```

NumPy lexicographic sorting makes horizontal travel the primary key. Vertical clearance only breaks ties. A raised ankle or toe that briefly stops moving horizontally can consequently become the selected support witness.

That witness controls global XY integration. During trailing-foot deceleration, this can inject incorrect pelvis motion into the projected reference.

A concrete alternative for offline comparison is a dimensionally consistent cost

```python
speed = travel / dt
height = clearance
score = speed / 0.10 + height / 0.025
```

with support-switch hysteresis and a preference for low witnesses. The .025 m scale follows the projector's existing contact-height range. The .10 m/s normalization is a proposed tuning value. Raw witness telemetry is missing, so the frequency of incorrect support selection is presently unknown.

### 9.4 Reduce trailing-knee persistence at genuine double support

**Location:** `yq52_pure_np_frontend.py:2227–2285, 2343–2363`.

The current projector computes

```text
clearance_i = max(0, gap_i − min(gap))
foot_z_i = .0411 + clearance_i + lift
swing_fraction_i = clip(clearance_i / .075, 0, 1)
```

Its knee prior is

```text
flex = clip(.18 + 2 × acos(clip((distance − .048) / .335,
                                .52, 1)), .24, 2.20)
```

with knee regularization `.65`, hard lower bound `.14 rad`, previous-frame bound ±.20 rad and foot-position task weight `26.0`.

The nominal standing knee is `.22 rad`. The prior's lower limit of `.24 rad` alone explains only .02 rad. It cannot account for the measured .335–.438 rad closing asymmetries. The leg-distance and pelvis-height terms deserve closer attention.

The existing contact estimate is

```text
contact = clip(1 − gap/.025, 0, 1)
        × clip(1 − |ankle_vz|/.35, .25, 1)
        × clip(trust, .25, 1)
```

A narrowly targeted offline candidate is to add a symmetric-knee cost during verified, settled double support:

```text
D = min(contact_left, contact_right)
    × clip(1 − |foot_dx|/.060, 0, 1)

J_extra = λ × D² × (q[3] − q[9])²
```

For the existing DLS system, the additional normal-matrix term is `λD² vvᵀ`, where `v=e₃−e₉`, with the corresponding residual gradient. An initial offline comparison at `λ=.15` and `.30` is modest relative to the existing `.65` knee regularization.

The term should remain disabled during swing, deliberate split stance and unreliable contact. It preserves the existing foot, collision and torque constraints. The current evidence does not support globally forcing both knees straight or increasing every swing-foot height.

### 9.5 Account for the current reference timing

**Locations:** `yq52_pure_np_frontend.py:3001, 3251–3278, 4475–4481`, `q1_onboard_policy.py:174–215`, `yq52_fast_math.cpp:547–663`.

The PC critically damped filter uses `ωₙ=34 s⁻¹`. Its scalar step response reaches 14.9% after 20 ms, 60.5% after 60 ms and 91.4% after 120 ms.

The onboard 11-frame FIFO constructs goal frames 1–10. The contact/endpoint feedback uses frames 1–4, which are 120–180 ms behind the newest emitted reference. The CGFA displacement uses frames 0→1. The measured sagittal separation lag of 160–200 ms is consistent with substantial historical-reference dependence.

The sender already returns `window.frames[-1]`, so introducing another nine-frame delay would be particularly damaging. Changing the C++ feature indexing also changes the trained input semantics and cannot be justified by the current evidence alone.

### 9.6 Preserve the ankle protection and expose the missing diagnostic

**Locations:** `yq52_hal_cpp.cpp:533–565`, `q1_onboard_yq52_bridge.py:738–776`.

The most useful additional numerical diagnostic for the ankle is

```text
feasible_width = hi − lo
slew_margin = 0.20 − |desired − previous_target|
pd_margin = effort − |kp × (target − q) − kd × qd|
```

The exact failure snapshot requires the joint index, q, q̇, previous actual target, desired target, ramp substep, `lo`, `hi`, and feedback ages from the triggering HAL iteration. The current logger discards those values.

The actor recorder would likewise need the actual previous sent target and the three model input tensors to support exact INT8/FP32 forensic replay of walking.

---

**Bottom line:** the measured low-frequency jitter is dominated by a velocity- and phase-sensitive robot/policy interaction that persists under a stationary reference. INT8 contributes measurable fine noise but does not explain the large oscillation. The 收脚 problem has a substantial upstream component, with approximately 22° of requested trailing-knee asymmetry in the clearest repeated events, combined with 160–200 ms of measured reference-to-motion lag. The ankle stop is a downstream safety event. The historical V7 gains already match today's gains, making the changed frontend, actor input semantics, feedback response and command timing the more consequential differences.