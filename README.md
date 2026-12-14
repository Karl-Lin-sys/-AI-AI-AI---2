# Robot Arm 2D/3D Computer Vision Pipeline (NIST CSF 2.0 Aligned)

A portfolio-ready Python project demonstrating **low-latency 2D/3D robotic vision**, **leakage-free dataset hygiene**, **NIST Cybersecurity Framework (CSF) 2.0** controls, and **Taiwan regulatory alignment** (PDPA, OSHA, and the AI Basic Act).

---

## How It Works — Explained Like You're Three, Eh! (Canadian English)

Imagine a big helper **robot arm** in a factory:
1. **The Robot's Eyes:** One camera takes flat pictures (like a colouring book), and another eye measures how far away each toy block is in 3D.
2. **Picking Up Blocks Safely:** The robot finds the middle of the block, checks that it isn't reaching outside its safe playpen, and gently picks it up. If anything looks weird or blurry, the robot stops right away!
3. **No Peeking at Test Answers:** When we teach the robot, we don't let it practise on the exact same picture it will be tested on later, and we make sure it practises on rare blocks too—not just the common ones.
4. **Locking the Diary (Privacy & Safety):** We never save pictures of people's faces, and we lock our robot's brain files with a secret digital seal so nobody can tamper with them.

---

## Architecture & Big-O Complexity

| Module | Function | Time Complexity | Space Complexity | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `vision_pipeline.py` | `preprocess_rgb_frame` | $O(H' W')$ | $O(H' W')$ | Bilinear resize & $[0, 1]$ normalization |
| `vision_pipeline.py` | `backproject_depth_roi` | $O(B_H B_W)$ | $O(N)$ | Pinhole back-projection of valid depth pixels to 3D points |
| `vision_pipeline.py` | `estimate_grasp_pose` | $O(N)$ | $O(N)$ | 3D centroid + safety-zone validation |
| `dataset_hygiene.py` | `split_by_scene_id` | $O(M)$ | $O(M)$ | Scene-grouped split preventing temporal frame leakage |
| `dataset_hygiene.py` | `evaluate_per_class_metrics` | $O(M + K)$ | $O(K)$ | Per-class Precision/Recall/F1 (avoids class-imbalance bias) |
| `security.py` | `verify_model_checksum` | $O(S)$ | $O(1)$ | Streaming SHA-256 verification of model weights ($S$ = file bytes) |

---

## NIST CSF 2.0 & Taiwan Legal Compliance

See [docs/NIST_CSF_COMPLIANCE.md](docs/NIST_CSF_COMPLIANCE.md) for the full mapping across **Govern, Identify, Protect, Detect, Respond, and Recover**, plus alignment with Taiwan's **Personal Data Protection Act (PDPA)**, **Occupational Safety and Health Act (OSHA)**, and **AI Basic Act**.

---

## Quick Start

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
