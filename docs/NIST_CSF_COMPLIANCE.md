# NIST CSF 2.0 & Taiwan Regulatory Compliance Mapping

## 1. NIST Cybersecurity Framework (CSF) 2.0 Core Functions

| Function | Control in This Project | Implementation Reference |
| :--- | :--- | :--- |
| **Govern (GV)** | Explicit safety limits, latency budgets, and model checksum policies in `PipelineConfig`. | `src/robot_cv/config.py` |
| **Identify (ID)** | Asset and model version tracking via `model_id` and expected SHA-256 digest. | `src/robot_cv/config.py` |
| **Protect (PR)** | Streaming SHA-256 verification before loading model weights; ephemeral in-memory frame processing (no raw RGB disk persistence by default). | `src/robot_cv/security.py` |
| **Detect (DE)** | Structured JSON audit logging for latency budget violations, tampered weights, and out-of-bounds grasp targets. | `src/robot_cv/security.py` |
| **Respond (RS)** | Fail-safe rejection (`is_safe=False`, `status="ESTOP_OUT_OF_BOUNDS"`) whenever a predicted 3D target falls outside the calibrated robot workspace. | `src/robot_cv/vision_pipeline.py` |
| **Recover (RC)** | Deterministic fallback behaviour and offline golden-checksum verification prior to resuming automated grasping. | `src/robot_cv/security.py` |

## 2. Taiwan Legal Compliance

* **Personal Data Protection Act (PDPA):**
  * Industrial cameras must be scoped to the workpiece conveyor zone.
  * Raw RGB frames are processed ephemerally in memory (`store_raw_frames=False` by default) to minimize accidental collection of worker facial/biometric data.
* **Occupational Safety and Health Act (OSHA):**
  * Robotic arm targets are validated against calibrated 3D workspace bounds (`SafetyZone`) before any motion command is emitted, supporting physical/sensor safeguarding (ISO 10218 / CNS standards).
* **Artificial Intelligence Basic Act:**
  * Supports human autonomy/oversight (fail-safe stop on anomaly), safety, privacy governance, and auditability via structured logs.
