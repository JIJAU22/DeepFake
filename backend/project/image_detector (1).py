import cv2 # type: ignore
import numpy as np # type: ignore
import mediapipe as mp  # type: ignore
from mediapipe.tasks import python as mp_python  # type: ignore
from mediapipe.tasks.python import vision as mp_vision  # type: ignore
from scipy import fftpack # type: ignore
from PIL import Image
import os
import uuid
import math

# ──────────────────────────────────────────────
# MediaPipe Tasks API setup
# ──────────────────────────────────────────────
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# Landmark index groups (MediaPipe 468-point mesh)
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LEFT_IRIS_IDX  = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]
FOREHEAD_IDX   = [10, 338, 297, 332, 284]
LEFT_CHEEK_IDX = [116, 123, 147, 187, 207]
RIGHT_CHEEK_IDX = [345, 352, 376, 411, 427]
FACE_OVAL_IDX  = [10, 338, 297, 332, 284, 251, 389, 356, 454,
                  323, 361, 288, 397, 365, 379, 378, 400, 377,
                  152, 148, 176, 149, 150, 136, 172, 58, 132,
                  93, 234, 127, 162, 21, 54, 103, 67, 109]


class ImageDetector:
    """Deepfake image detector with 4 explainable evidence flags."""

    def __init__(self, results_dir: str = "static/results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

    # ================================================================
    # PUBLIC API
    # ================================================================
    def analyze(self, image_path: str) -> dict:
        """
        Analyze a single image for deepfake indicators.

        Returns dict with:
          verdict, confidence, risk_score, evidence[], heatmap_url
        """
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            return self._error("Could not read image file.")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape

        # --- Detect face + landmarks ---------------------------------
        base_options = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        with mp_vision.FaceLandmarker.create_from_options(options) as face_landmarker:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            results = face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            return self._error("No face detected in the image.")

        landmarks = results.face_landmarks[0]
        pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks])

        # --- Extract face ROI ----------------------------------------
        face_roi, roi_offset = self._extract_face_roi(img_bgr, pts)
        if face_roi is None:
            return self._error("Could not extract face region.")

        # --- Run 4 evidence analyses ---------------------------------
        facial_result   = self._analyze_facial_inconsistency(img_bgr, pts, face_roi)
        artifact_result = self._analyze_artifacts(img_bgr, pts, face_roi, roi_offset)
        frequency_result = self._analyze_frequency(face_roi)
        gaze_result     = self._analyze_eye_gaze(pts)

        # --- Compute overall confidence ------------------------------
        confidence = (
            facial_result["score"]   * 0.25 +
            artifact_result["score"] * 0.30 +
            frequency_result["score"] * 0.25 +
            gaze_result["score"]     * 0.20
        )
        confidence_pct: float = float(min(max(confidence, 0), 100))
        confidence = float(f"{confidence_pct:.1f}")
        risk_pct: float = float(confidence_pct / 10)
        risk_score = float(f"{risk_pct:.1f}")

        if confidence >= 65:
            verdict = "LIKELY FAKE"
        elif confidence >= 40:
            verdict = "SUSPICIOUS"
        else:
            verdict = "LIKELY REAL"

        # --- Generate heatmap ----------------------------------------
        heatmap_filename = self._generate_heatmap(
            img_bgr, pts, face_roi, roi_offset,
            facial_result, artifact_result, frequency_result, gaze_result,
        )

        return {
            "verdict": verdict,
            "confidence": confidence,
            "risk_score": risk_score,
            "media_type": "image",
            "evidence": [
                {
                    "flag": "Facial Inconsistency",
                    "score": facial_result["score"],
                    "detail": facial_result["detail"],
                    "icon": "👁️",
                },
                {
                    "flag": "Artifact Detection",
                    "score": artifact_result["score"],
                    "detail": artifact_result["detail"],
                    "icon": "🔍",
                },
                {
                    "flag": "Frequency Analysis",
                    "score": frequency_result["score"],
                    "detail": frequency_result["detail"],
                    "icon": "📊",
                },
                {
                    "flag": "Eye Gaze Analysis",
                    "score": gaze_result["score"],
                    "detail": gaze_result["detail"],
                    "icon": "👀",
                },
            ],
            "heatmap_url": f"/static/results/{heatmap_filename}",
        }

    # ================================================================
    # 1. FACIAL INCONSISTENCY
    # ================================================================
    def _analyze_facial_inconsistency(self, img_bgr, pts, face_roi) -> dict:
        score = 0
        details = []

        # --- Eye symmetry -------------------------------------------
        left_eye  = pts[LEFT_EYE_IDX]
        right_eye = pts[RIGHT_EYE_IDX]

        def eye_aspect_ratio(eye_pts):
            v1 = np.linalg.norm(eye_pts[1] - eye_pts[5])
            v2 = np.linalg.norm(eye_pts[2] - eye_pts[4])
            h  = np.linalg.norm(eye_pts[0] - eye_pts[3])
            return (v1 + v2) / (2.0 * h + 1e-6)

        left_ear  = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear_diff  = abs(left_ear - right_ear) / (max(left_ear, right_ear) + 1e-6)

        # Asymmetry beyond 15% is suspicious
        eye_sym_score = min(ear_diff / 0.30 * 100, 100)
        if eye_sym_score > 30:
            details.append(f"Eye asymmetry detected ({ear_diff:.0%} difference)")
        score += eye_sym_score * 0.5

        # --- Skin texture smoothness --------------------------------
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()

        # Natural faces: laplacian variance typically 200-2000+
        # Over-smoothed deepfakes: typically < 100
        if laplacian_var < 50:
            texture_score = 95
            details.append("Extremely over-smoothed skin texture")
        elif laplacian_var < 100:
            texture_score = 75
            details.append("Noticeably smooth skin texture")
        elif laplacian_var < 200:
            texture_score = 50
            details.append("Moderately smooth skin texture")
        elif laplacian_var < 500:
            texture_score = 25
            details.append("Slightly smooth texture")
        else:
            texture_score = 5

        score += texture_score * 0.5
        clamped: float = float(min(max(score, 0), 100))
        score = float(f"{clamped:.1f}")

        if not details:
            details.append("No significant facial inconsistencies found")

        return {"score": score, "detail": "; ".join(details)}

    # ================================================================
    # 2. ARTIFACT DETECTION
    # ================================================================
    def _analyze_artifacts(self, img_bgr, pts, face_roi, roi_offset) -> dict:
        score = 0
        details = []
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # --- Face boundary mask -------------------------------------
        face_oval_pts = pts[FACE_OVAL_IDX].astype('int32')
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, face_oval_pts, 255)

        # Dilate to get boundary region
        kernel = np.ones((15, 15), np.uint8)
        dilated  = cv2.dilate(mask, kernel, iterations=2)
        boundary = cv2.bitwise_xor(dilated, mask)

        # --- Compression artifact analysis on boundary ---------------
        boundary_region = cv2.bitwise_and(gray, gray, mask=boundary)
        if boundary_region.any():
            # Check for block artifacts (8x8 DCT grid)
            h, w = boundary_region.shape
            block_diffs = []
            for y in range(0, h - 8, 8):
                for x in range(0, w - 8, 8):
                    block = np.asarray(boundary_region[y:y+8, x:x+8], dtype=float)  # type: ignore
                    if block.shape == (8, 8) and block.any():
                        dct_block = fftpack.dct(fftpack.dct(block, axis=0), axis=1)
                        high_freq_energy = np.sum(np.abs(dct_block[4:, 4:]))
                        total_energy = np.sum(np.abs(dct_block)) + 1e-6
                        block_diffs.append(high_freq_energy / total_energy)

            if block_diffs:
                avg_hf_ratio = np.mean(block_diffs)
                # High ratio at boundary = unusual compression artifacts
                if avg_hf_ratio > 0.3:
                    artifact_score = 85
                    details.append("High compression artifacts at face boundary")
                elif avg_hf_ratio > 0.2:
                    artifact_score = 60
                    details.append("Moderate compression artifacts at boundary")
                elif avg_hf_ratio > 0.1:
                    artifact_score = 35
                    details.append("Minor boundary artifacts detected")
                else:
                    artifact_score = 10
                score += artifact_score * 0.5

        # --- Color inconsistency at boundary -------------------------
        inside_mask  = cv2.erode(mask, kernel, iterations=1)
        outside_mask = cv2.bitwise_and(
            cv2.bitwise_not(mask),
            cv2.dilate(mask, kernel, iterations=1),
        )
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

        inside_mean  = cv2.mean(img_lab, mask=inside_mask)[:3]
        outside_mean = cv2.mean(img_lab, mask=outside_mask)[:3]
        color_diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(inside_mean, outside_mean)))

        # Large color difference at face edge is suspicious
        if color_diff > 40:
            color_score = 85
            details.append("Strong color mismatch at face boundary")
        elif color_diff > 25:
            color_score = 55
            details.append("Noticeable color shift at face boundary")
        elif color_diff > 15:
            color_score = 30
            details.append("Slight color inconsistency at boundary")
        else:
            color_score = 5

        score += color_score * 0.5
        clamped: float = float(min(max(score, 0), 100))
        score = float(f"{clamped:.1f}")

        if not details:
            details.append("No significant artifacts detected")

        return {"score": score, "detail": "; ".join(details)}

    # ================================================================
    # 3. FREQUENCY ANALYSIS
    # ================================================================
    def _analyze_frequency(self, face_roi) -> dict:
        details = []
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY).astype('float64')

        # --- 2D FFT → power spectrum --------------------------------
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift) + 1e-10
        power_spectrum = np.log(magnitude)

        # --- Azimuthally averaged power spectrum ---------------------
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        radius = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
        max_r = min(cx, cy)

        radial_profile = np.zeros(max_r)
        for r in range(max_r):
            ring = power_spectrum[radius == r]
            if len(ring) > 0:
                radial_profile[r] = ring.mean()

        # --- Analyze frequency rolloff -------------------------------
        # Natural images follow ~1/f power law
        # Deepfakes often show steeper rolloff or anomalous peaks
        if max_r > 10:
            low_freq  = np.mean(radial_profile[1:max_r // 4])
            mid_freq  = np.mean(radial_profile[max_r // 4:max_r // 2])
            high_freq = np.mean(radial_profile[max_r // 2:])

            # Ratios for natural vs synthetic
            hf_ratio = high_freq / (low_freq + 1e-6)
            mf_ratio = mid_freq / (low_freq + 1e-6)

            # Compute spectral slope (should be roughly linear on log-log)
            freqs = np.arange(1, max_r)
            log_freqs = np.log(freqs + 1e-6)
            log_power = radial_profile[1:]

            # Fit line to log-log
            if len(log_freqs) > 2:
                coeffs = np.polyfit(log_freqs, log_power, 1)
                slope = coeffs[0]
                # Natural images: slope ~ -1 to -2
                # Deepfakes: often -2.5 to -4 (too steep) or > -0.5 (too flat)
                if slope < -3.0:
                    freq_score = 80
                    details.append(f"Abnormally steep frequency rolloff (slope: {slope:.2f})")
                elif slope < -2.5:
                    freq_score = 55
                    details.append(f"Steeper than natural frequency rolloff (slope: {slope:.2f})")
                elif slope > -0.5:
                    freq_score = 70
                    details.append(f"Unusually flat frequency spectrum (slope: {slope:.2f})")
                else:
                    freq_score = 15
            else:
                freq_score = 50

            # Check for unnatural peaks in mid-range
            if max_r > 20:
                mid_section = radial_profile[max_r // 4:3 * max_r // 4]
                if len(mid_section) > 5:
                    std_dev = np.std(mid_section)
                    mean_val = np.mean(mid_section)
                    cv_ratio = std_dev / (mean_val + 1e-6)
                    if cv_ratio > 0.3:
                        freq_score = min(freq_score + 20, 100)
                        details.append("Anomalous spectral peaks detected")
        else:
            freq_score = 50
            details.append("Face region too small for reliable frequency analysis")

        clamped: float = float(min(max(freq_score, 0), 100))
        freq_score = float(f"{clamped:.1f}")
        if not details:
            details.append("Frequency spectrum appears natural")

        return {"score": freq_score, "detail": "; ".join(details)}

    # ================================================================
    # 4. EYE GAZE ANALYSIS
    # ================================================================
    def _analyze_eye_gaze(self, pts) -> dict:
        details = []
        score = 0

        # Check if we have iris landmarks (indices 468-477)
        if len(pts) < 478:
            return {"score": 30, "detail": "Iris landmarks not available for gaze analysis"}

        # --- Iris centre relative to eye corners ---------------------
        left_iris_center  = np.mean(pts[LEFT_IRIS_IDX], axis=0)
        right_iris_center = np.mean(pts[RIGHT_IRIS_IDX], axis=0)

        left_eye_center  = np.mean(pts[LEFT_EYE_IDX], axis=0)
        right_eye_center = np.mean(pts[RIGHT_EYE_IDX], axis=0)

        # Gaze direction vectors (iris offset from eye center)
        left_gaze  = left_iris_center - left_eye_center
        right_gaze = right_iris_center - right_eye_center

        # --- Gaze convergence: both eyes should look roughly same direction
        gaze_diff = np.linalg.norm(left_gaze - right_gaze)
        eye_width = np.linalg.norm(pts[LEFT_EYE_IDX[0]] - pts[LEFT_EYE_IDX[3]])

        if eye_width > 0:
            relative_diff = gaze_diff / eye_width
        else:
            relative_diff = 0

        if relative_diff > 0.5:
            convergence_score = 90
            details.append("Eyes looking in significantly different directions")
        elif relative_diff > 0.3:
            convergence_score = 60
            details.append("Noticeable gaze divergence between eyes")
        elif relative_diff > 0.15:
            convergence_score = 35
            details.append("Slight gaze inconsistency")
        else:
            convergence_score = 5

        score += convergence_score * 0.5

        # --- Pupil shape analysis ------------------------------------
        def pupil_roundness(iris_pts):
            center = np.mean(iris_pts, axis=0)
            dists = [np.linalg.norm(p - center) for p in iris_pts]
            if len(dists) < 2:
                return 1.0
            return np.std(dists) / (np.mean(dists) + 1e-6)

        left_roundness  = pupil_roundness(pts[LEFT_IRIS_IDX])
        right_roundness = pupil_roundness(pts[RIGHT_IRIS_IDX])
        avg_roundness   = (left_roundness + right_roundness) / 2

        if avg_roundness > 0.4:
            shape_score = 80
            details.append("Irregular pupil shape detected")
        elif avg_roundness > 0.25:
            shape_score = 50
            details.append("Slightly irregular pupil geometry")
        else:
            shape_score = 5

        score += shape_score * 0.5
        clamped: float = float(min(max(score, 0), 100))
        score = float(f"{clamped:.1f}")

        if not details:
            details.append("Eye gaze appears natural")

        return {"score": score, "detail": "; ".join(details)}

    # ================================================================
    # HEATMAP GENERATION
    # ================================================================
    def _generate_heatmap(self, img_bgr, pts, face_roi, roi_offset,
                          facial_r, artifact_r, frequency_r, gaze_r) -> str:
        """Create a heatmap overlay highlighting suspicious regions."""
        overlay = img_bgr.copy()
        h, w = img_bgr.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)

        ox, oy = roi_offset
        fh, fw = face_roi.shape[:2]

        # --- Paint suspicious regions based on scores ----------------

        # Eye region heat (gaze + facial inconsistency)
        eye_score = (gaze_r["score"] + facial_r["score"]) / 200
        for idx_group in [LEFT_EYE_IDX, RIGHT_EYE_IDX, LEFT_IRIS_IDX, RIGHT_IRIS_IDX]:
            if max(idx_group) < len(pts):
                eye_pts = pts[idx_group].astype('int32')
                center = tuple(np.mean(eye_pts, axis=0).astype(int))
                radius = int(np.linalg.norm(eye_pts[0] - eye_pts[-1]) * 1.5) + 10
                cv2.circle(heatmap, center, radius, float(eye_score), -1)

        # Face boundary heat (artifact score)
        boundary_score = artifact_r["score"] / 100
        face_oval_pts = pts[FACE_OVAL_IDX].astype('int32')
        mask_inner = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask_inner, face_oval_pts, 255)
        kernel = np.ones((20, 20), np.uint8)
        mask_outer = cv2.dilate(mask_inner, kernel, iterations=2)
        boundary_mask = cv2.bitwise_xor(mask_outer, mask_inner)
        heatmap[boundary_mask > 0] = np.maximum(
            heatmap[boundary_mask > 0], boundary_score
        )

        # General face region heat (frequency analysis)
        freq_score = frequency_r["score"] / 100 * 0.4
        face_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(face_mask, face_oval_pts, 255)
        heatmap[face_mask > 0] = np.maximum(heatmap[face_mask > 0], freq_score)

        # --- Apply colormap and blend --------------------------------
        heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)
        heatmap_normalized = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

        # Only overlay where heatmap is meaningful
        mask = heatmap_normalized > 15
        alpha = 0.45
        overlay[mask] = cv2.addWeighted(
            overlay, 1 - alpha, heatmap_colored, alpha, 0
        )[mask]

        # --- Save ----------------------------------------------------
        filename = f"heatmap_{uuid.uuid4().hex[:8]}.png"  # type: ignore
        filepath = os.path.join(self.results_dir, filename)
        cv2.imwrite(filepath, overlay)

        return filename

    # ================================================================
    # HELPERS
    # ================================================================
    def _extract_face_roi(self, img_bgr, pts):
        """Crop face region with a small margin."""
        h, w = img_bgr.shape[:2]
        x_min = max(int(pts[:, 0].min()) - 20, 0)
        y_min = max(int(pts[:, 1].min()) - 20, 0)
        x_max = min(int(pts[:, 0].max()) + 20, w)
        y_max = min(int(pts[:, 1].max()) + 20, h)

        roi = img_bgr[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return None, (0, 0)
        return roi, (x_min, y_min)

    @staticmethod
    def _error(message: str) -> dict:
        return {
            "verdict": "ERROR",
            "confidence": 0,
            "risk_score": 0,
            "media_type": "image",
            "evidence": [],
            "heatmap_url": None,
            "error": message,
        }


# Quick standalone test
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python image_detector.py <image_path>")
        sys.exit(1)

    detector = ImageDetector()
    result = detector.analyze(sys.argv[1])
    import json
    print(json.dumps(result, indent=2))
