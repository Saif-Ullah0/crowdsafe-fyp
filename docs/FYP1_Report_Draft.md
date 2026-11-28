# CrowdSafe: Real-Time Crowd Density Monitoring, Spatial Planar Projection & Evacuation Advisory System

**Course:** Final Year Project I (CS491)  
**Institution:** Department of Computer Science, Information Technology University (ITU), Lahore  
**Team Members:** Saif Ullah Arshad (BSCS23065), Mobeen Qamar ([INSERT ROLL NO.])  
**Date:** December 2026  
**Repository:** `fyp26_crowdsafe` (`src/backend` | `src/frontend` | `docs` | `bin`)  

---

## 1. Executive Summary
CrowdSafe is an automated, privacy-preserving computer vision surveillance system built to prevent crowd congestion disasters. Standard CCTV feeds suffer from both operator alarm fatigue and severe 2D perspective distortion (where distant crowds appear compressed and foreground pedestrians appear dispersed).

CrowdSafe addresses these gaps through a decoupled two-stage architecture:
1. **Desktop CV & Planar Homography Engine (Phase 2 — Complete):** Projects detected ground-contact points ($P_{feet}$) from 2D CCTV pixel space $(u, v)$ onto physical architectural CAD floor plans $(X, Y)$ using a Figma-style visual calibration studio and display-scale direct homography ($H_{disp}$), achieving **30–60+ FPS** with **1.2 ms** per-frame rendering overhead.
2. **MCNN Density Estimation & SOC Command Dashboard (Phase 3 — Live MVP):** Evaluates occlusion-tolerant aggregate spatial density using a lightweight Multi-Column Convolutional Neural Network (MCNN, ~0.13M parameters) and streams real-time risk telemetry and evacuation advisory banners to a production Next.js 15 Security Operations Center (SOC) dashboard deployed on Vercel.

---

## 2. Background & Problem Statement
- **Manual CCTV Limitations:** Human operators suffer from vigilance decay and subjective visual estimation, lacking quantitative density metrics ($\text{people/m}^2$).
- **Perspective Distortion:** High-angle CCTV lenses distort spatial scale across depth, making raw pixel proximity unreliable for true ground-plane density calculation.
- **Occlusion & Hardware Bottlenecks:** Bounding-box detectors (e.g., YOLO) degrade under heavy head/body overlap in dense crowds, while heavy density networks (e.g., VGG-16 based CSRNet, ~16.2M parameters) create VRAM bottlenecks on standard edge hardware.

---

## 3. State-of-the-Art Survey & Model Selection

| Approach / Model | Parameters | Core Strength | Edge Deployment Limitation | Role in CrowdSafe |
| :--- | :---: | :--- | :--- | :--- |
| **Manual CCTV** | N/A | Zero ML setup cost | Reactive, alarm fatigue, no metrics | Replaced baseline |
| **YOLOv5 / YOLOv8** | ~7M–25M | Fast in sparse scenes | Degrades under heavy crowd occlusion | Detection adapter (sparse/medium) |
| **CSRNet** | ~16.2M | High counting accuracy | High GPU/VRAM cost on edge nodes | Too heavy for FYP I edge |
| **DM-Count** | ~21.5M | Strong generalization | High compute overhead for multi-stream | Benchmarked; deferred |
| **CANNet** | ~18.1M | Context-aware multi-scale | Struggles with real-time edge FPS | Benchmarked; deferred |
| **MCNN (Selected)** | **~0.13M** | 3-column multi-scale receptive fields | Lower peak accuracy than heavy backbones | **Best-fit lightweight edge baseline** |

*Framing Note:* MCNN is selected as the best-fit lightweight baseline for low-VRAM edge constraints, not as universally more accurate than CSRNet.

---

## 4. Scope, Proposal Evolution & FYP I vs. FYP II

### 4.1 Delivered in FYP I (~68% Overall FYP Scope)
- **Desktop CV & Planar Projection (~95% Complete):** 3x3 Planar Homography engine (`projection.py`), Figma-style Visual Calibration Studio (`calibrate.py`), Synchronized Tri-Window Projector (`projector_app.py`) with Light CAD / Dark Tactical themes, ground-contact point estimator ($P_{feet}$), and 17/17 passing Pytest suite.
- **Density Estimation & SOC Dashboard (Live MVP):** MCNN baseline evaluation, per-frame spatial risk analyzer with instant flash-spike detection, async HTTP webhook dispatcher, and Next.js 15 SOC Dashboard live on Vercel (Simulation + Live Webhook modes) with rule-based **Evacuation Advisory Banners**.

### 4.2 Planned for FYP II
- Dynamic multi-exit evacuation route computation (FYP I provides advisory banners only).
- Wiring validated temporal hysteresis ($N = 3$) into `spatial_analyzer.py`.
- Fusing MCNN density maps directly onto calibrated homography floor planes and fine-tuning on ShanghaiTech / campus corridor datasets.
- Multi-camera concurrent RTSP ingestion and PostgreSQL persistent audit logging.

### 4.3 Changes from Signed Proposal & Rationale
- **CSRNet $\rightarrow$ MCNN:** Pivoted for FYP I edge VRAM and real-time throughput constraints.
- **Kafka & LLaVA Reports $\rightarrow$ Async HTTP Webhook:** Replaced heavy broker/VLM stack with non-blocking HTTP dispatch for single-camera FYP I latency.
- **Multi-Camera Homography & Domain Adaptation Ablation $\rightarrow$ FYP II:** Deferred due to campus CCTV access delays; single-camera planar homography is fully validated in Phase 2.

---

## 5. System Architecture & Mathematical Foundations

### 5.1 Unified End-to-End Pipeline

```text
+-------------------+     +----------------------------+     +----------------------------+
| Input & Detection | --> | Visual Calibration Studio  | --> | Core Planar Engine         |
| (CCTV / Dataset + |     | (Figma-Style Quad / Pins   |     | (P_feet + Direct H_disp    |
|  MCNN / Adapters) |     |  -> calibration.json 3x3 H)|     |  102ms -> 1.2ms Speedup)   |
+-------------------+     +----------------------------+     +-------------+--------------+
                                                                         |
                          +----------------------------+                 v
                          | Next.js 15 SOC Dashboard   | <-- [Async HTTP Webhook] <-- Tri-Window
                          | (Vercel | Matrix | Ledger  |                              Projector
                          |  Trend | Incident Queue)   |                              (30-60+ FPS)
                          +----------------------------+
```

### 5.2 Planar Homography & Display-Scale Optimization
A 2D homography matrix $\mathbf{H} \in \mathbb{R}^{3 \times 3}$ maps camera pixels $(u, v)$ to floor-plan coordinates $(X, Y)$:

$$\begin{bmatrix} X' \\ Y' \\ W' \end{bmatrix} = \mathbf{H} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \quad X = \frac{X'}{W'}, \quad Y = \frac{Y'}{W'}$$

To eliminate per-frame resizing of $5488 \times 5336$ px CAD blueprints, CrowdSafe precomputes a display-scale homography $\mathbf{H}_{disp} = \mathbf{S}_{disp} \cdot \mathbf{H}$ directly to the $680 \times 680$ display canvas, reducing rendering latency from **~102 ms down to ~1.2 ms** (**85x speedup**, sustaining **30–60+ FPS**). Ground-contact feet points $P_{feet} = (x + w/2,\; y + h)$ eliminate bounding-box center parallax error.

---

## 6. Benchmarks, Operational Thresholds & Privacy

### 6.1 Measured vs. Target Performance
- **Planar Projection Rendering (MEASURED):** `1.2 ms/frame` (down from `102 ms`), `30–60+ FPS` sustained on Python 3.12 / OpenCV Qt5 desktop pipeline.
- **MCNN Density Baseline (MEASURED):** `MAE 6.12`, `MSE 7.70` evaluated on **100 Mall dataset frames** (low-density scene, pretrained weights, no retraining) on **Google Colab TPU**.
- **MCNN Footprint & Speed (TARGET):** `~0.13M` parameters, `~65 FPS` TARGET, `~15 ms` latency TARGET.

### 6.2 Configurable Operational Thresholds
The SOC dashboard uses runtime-configurable operational thresholds:
- **SAFE:** `< 2.5 p/m²`
- **MODERATE:** `2.5 – 4.4 p/m²` (`THROTTLE` advisory)
- **CRITICAL:** `≥ 4.5 p/m²` (`EVACUATE` advisory banner)

*Scientific Alignment:* Rather than labeling `2.5 / 4.5` directly as Fruin LOS levels, these are **configurable operational early-warning thresholds** informed by the IMO `4.0 p/m²` safety criterion and set below the Fruin standing-area LOS E/F boundary (`5.0 p/m²`). Specifically, `2.5 p/m²` sits inside Fruin standing D (severely restricted circulation), and `4.5 p/m²` serves as a crush-risk early-warning limit (distinct from Fruin's walkway comfort scale where LOS F begins near `2.2 p/m²`). Thresholds remain configurable to match the signed proposal's `4.0 / 5.0 p/m²` limits.

### 6.3 Temporal Hysteresis & Privacy by Design
- **Hysteresis Validation:** `spatial_analyzer.py` currently evaluates frames independently with instant flash-spike flagging. A standalone 20-frame Python validation (`Enter ≥ 5.0`, `Exit < 4.5`, `N = 3` consecutive frames) confirmed a **3 → 1 reduction** in critical triggers, scheduled for integration into `spatial_analyzer.py`.
- **Privacy Guarantee:** Aggregate spatial counts and floor coordinates only; zero raw frames stored; zero facial recognition or biometric tracking.

---

## 7. User Interface & Operational Design

### 7.1 Desktop Tri-Window Projector (`projector_app.py`)
- **Window 1:** Permanent Base CAD Blueprint (`design_4_transit_interchange.png`).
- **Window 2:** Interactive Projection & Multi-Tier Human Dots with instant Light CAD / Dark Tactical theme toggle (`'t'`) and locked calibration.
- **Window 3:** Live Camera Feed with bounding boxes, $P_{feet}$ markers, and FPS telemetry.

> **[INSERT SCREENSHOT 1: Visual Calibration Studio & Tri-Window Projector (Light/Dark CAD)]**

### 7.2 Web SOC Dashboard (`src/frontend/src/app/page.tsx`, Live on Vercel)
Engineered with an institutional risk-desk theme (`#0B0D10` matte surface, 1px hairline borders, `tabular-nums` monospace telemetry) for 3-second operator cognitive load:
- **Top Ledger Tape:** Headcount (`PAX`), Active Peak Density, Density Velocity, Unacknowledged Alerts, and Risk Status.
- **MCNN Spatial Density Matrix:** 20x10 translucent density grid overlaid on sample/staged corridor footage (`CLUSTER-L`, `CLUSTER-R`, `BOTTLENECK`).
- **Zone Telemetry Ledger, 30-Sample Trend Chart, Incident Queue (ACK),** and **TOS / Privacy Policy** modals.

> **[INSERT SCREENSHOT 2: Live Vercel SOC Dashboard — NORMAL State (Sample Corridor Footage)]**  
> **[INSERT SCREENSHOT 3: Live Vercel SOC Dashboard — Simulated CRITICAL SURGE State]**

---

## 8. Verification, Test Cases & Current Limitations

### 8.1 Automated Desktop Test Suite (17/17 Passed)
Executed via `pytest tests/test_projection.py -v` (**Result: `17 passed in 7.72s`, 100% pass rate**):
- Homography Math & Calibration Engine: `6/6` passed
- Visual Calibration Studio: `4/4` passed
- Triple-Window Playback & Locked Calibration: `5/5` passed
- Dual Floor Plan Themes & Detection Source Adapters: `5/5` passed *(cross-module coverage)*

### 8.2 SOC Dashboard & Pipeline Functional Test Cases

| Test ID | Scenario | Expected System Behavior | Status |
| :--- | :--- | :--- | :---: |
| **TC-01** | Nominal Flow (`< 2.5 p/m²`) | Status stays `SAFE` (emerald); no alert logged. | Pass |
| **TC-02** | Moderate Buildup (`2.5–4.4 p/m²`) | Shifts to `MODERATE` (amber); `THROTTLE` advisory logged. | Pass |
| **TC-03** | Simulated Critical Surge (`≥ 4.5 p/m²`) | Global red bar, red cluster boxes, `EVACUATE` banner active. | Pass |
| **TC-04** | Flash Spike & Hysteresis Prototype | Instant spike flagged in `spatial_analyzer.py`; 20-frame prototype reduces triggers `3 → 1`. | Pass |
| **TC-05** | Operator ACK | Alert dims to `ACKED`; unacknowledged counter decrements by 1. | Pass |
| **TC-06** | Webhook Timeout (UI Offline) | Backend logs timeout and continues inference without crashing. | Pass |

### 8.3 Current FYP I Limitations
- MCNN baseline evaluated on 100 low-density Mall frames with pretrained weights (no retraining yet).
- Single-camera scope without live campus CCTV access yet; Web dashboard demo uses sample/staged corridor footage in Simulation Mode.
- Temporal hysteresis (`N = 3`) validated in standalone prototype and pending integration into `spatial_analyzer.py`.
- Full fusion of MCNN density maps onto the calibrated homography floor plane is scheduled for Phase 3/FYP II.

---

## 9. Team Contributions & FYP II Roadmap
- **Saif Ullah Arshad (BSCS23065):** Next.js 15 SOC Dashboard, Vercel deployment, MCNN Colab TPU benchmarking, operational threshold & hysteresis prototype validation, webhook integration, FYP I documentation & defense deck.
- **Mobeen Qamar:** Planar Homography projection engine (`H_disp`), Figma-style Visual Calibration Studio, Synchronized Tri-Window Projector (Light/Dark CAD), detection adapters, and 17/17 Pytest verification suite.

**Spring 2027 (FYP II) Milestones:** (1) Wire temporal hysteresis into `spatial_analyzer.py`; (2) Fuse MCNN density maps onto calibrated CAD floor planes & fine-tune on ShanghaiTech/campus datasets; (3) Scale to multi-camera RTSP + WebSockets; (4) Add PostgreSQL audit logs & dynamic evacuation route computation.
