import 'dart:math' as math;
import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import '../capture/captured_image.dart';

class DetectedFace {
  // Bounding box in source-image pixel coordinates.
  final Rect boundingBox;
  // The five ArcFace landmarks in source-image pixel coordinates, in ML Kit's
  // subject-relative naming order: [leftEye, rightEye, nose, leftMouth,
  // rightMouth]. Null when ML Kit could not resolve all five (e.g. a steep
  // profile) — the embedder then falls back to a plain bounding-box crop.
  final List<Offset>? landmarks5;
  const DetectedFace(this.boundingBox, {this.landmarks5});
}

class FaceDetectorRunner {
  final FaceDetector _detector;

  FaceDetectorRunner()
      : _detector = FaceDetector(
          options: FaceDetectorOptions(
            performanceMode: FaceDetectorMode.accurate,
            // 005: landmarks drive the 5-point alignment in the embedder.
            enableLandmarks: true,
            enableContours: false,
            enableClassification: false,
            enableTracking: false,
            minFaceSize: 0.15,
          ),
        );

  // Returns the largest face by bounding-box area, or null if none.
  Future<DetectedFace?> detectLargest(CapturedImage image) async {
    final input = InputImage.fromFilePath(image.path);
    final faces = await _detector.processImage(input);
    if (faces.isEmpty) return null;
    final largest = faces.reduce((a, b) {
      final aArea = a.boundingBox.width * a.boundingBox.height;
      final bArea = b.boundingBox.width * b.boundingBox.height;
      return aArea >= bArea ? a : b;
    });
    return DetectedFace(largest.boundingBox, landmarks5: _extract5(largest));
  }

  // Pulls the five ArcFace landmarks ML Kit exposes. Returns null unless all
  // five are present, so the embedder can decide between aligned and fallback
  // paths on a single null check.
  List<Offset>? _extract5(Face face) {
    final le = face.landmarks[FaceLandmarkType.leftEye]?.position;
    final re = face.landmarks[FaceLandmarkType.rightEye]?.position;
    final no = face.landmarks[FaceLandmarkType.noseBase]?.position;
    final lm = face.landmarks[FaceLandmarkType.leftMouth]?.position;
    final rm = face.landmarks[FaceLandmarkType.rightMouth]?.position;
    if (le == null || re == null || no == null || lm == null || rm == null) {
      return null;
    }
    Offset off(math.Point<int> p) => Offset(p.x.toDouble(), p.y.toDouble());
    return [off(le), off(re), off(no), off(lm), off(rm)];
  }

  Future<void> close() => _detector.close();
}
