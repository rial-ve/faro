import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';

import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../capture/captured_image.dart';
import 'face_detector.dart';

const _modelAsset = 'assets/models/mobilefacenet.tflite';
const _inputSize = 112;
const _embeddingDim = 512;

// Canonical 5-point template ArcFace was trained against, for a 112x112 crop
// (insightface arcface_dst). Order: [leftEye, rightEye, nose, leftMouth,
// rightMouth] in *image* coordinates (smaller x = left of the image).
const _arcfaceDst = <List<double>>[
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

class FaceEmbedder {
  Interpreter? _interpreter;

  Future<void> _ensureLoaded() async {
    _interpreter ??= await Interpreter.fromAsset(_modelAsset);
  }

  // Align [face] to ArcFace's canonical 112x112 layout, run MobileFaceNet, and
  // return a 512-d L2-normalized embedding in the same vector space as the
  // server's mobilefacenet (experiment 003). The 5-point similarity warp is
  // what makes the phone embedding land in the same region of the sphere as
  // the server's insightface norm_crop — without it the deployed path lost
  // ~0.44 cosine (experiment 004 finding, closed in 005).
  Future<Float32List> embed(CapturedImage image, DetectedFace face) async {
    await _ensureLoaded();

    var decoded = img.decodeImage(image.bytes);
    if (decoded == null) {
      throw StateError('Could not decode image bytes');
    }
    // Bake EXIF orientation so the decoded pixel frame matches the upright
    // frame ML Kit reports landmarks in. No-op when there is no EXIF rotation.
    decoded = img.bakeOrientation(decoded);

    final img.Image aligned;
    final lm = face.landmarks5;
    if (lm != null) {
      aligned = _alignNormCrop(decoded, lm);
    } else {
      // Fallback for faces without a full landmark set (e.g. steep profile):
      // the legacy bounding-box square crop. Less accurate, but never crashes.
      final crop = _squareCrop(decoded, face);
      aligned = img.copyResize(
        crop,
        width: _inputSize,
        height: _inputSize,
        interpolation: img.Interpolation.linear,
      );
    }

    final input = _toNHWCNested(aligned);
    final output = List.generate(
      1,
      (_) => List<double>.filled(_embeddingDim, 0.0),
    );

    _interpreter!.run(input, output);

    return _l2Normalize(Float32List.fromList(output[0]));
  }

  // Warp [src] so the detected landmarks land on the canonical ArcFace template,
  // producing a 112x112 crop. Mirrors insightface's norm_crop: a similarity
  // transform (rotation + uniform scale + translation, no shear) estimated by
  // least squares, applied by inverse-mapping each output pixel and bilinearly
  // sampling the source. Validated offline against skimage norm_crop at
  // cos >= 0.9998 (scripts/smoke_recognize_embedding.py).
  img.Image _alignNormCrop(img.Image src, List<Offset> landmarks5) {
    // ML Kit names landmarks subject-relative (its "leftEye" is the subject's
    // left eye, which sits on the right of the image). arcface_dst is
    // image-relative. Sorting the eye pair and mouth pair by x makes the
    // correspondence robust to that naming, so we never feed a mirrored set.
    final eyes = [landmarks5[0], landmarks5[1]]
      ..sort((a, b) => a.dx.compareTo(b.dx));
    final mouth = [landmarks5[3], landmarks5[4]]
      ..sort((a, b) => a.dx.compareTo(b.dx));
    final srcPts = [eyes[0], eyes[1], landmarks5[2], mouth[0], mouth[1]];

    // Solve the similarity transform src -> dst parametrized as
    //   x' = a*x - b*y + tx ;  y' = b*x + a*y + ty
    // via the 4x4 normal equations over the five point correspondences.
    final n = List.generate(4, (_) => List<double>.filled(4, 0.0));
    final r = List<double>.filled(4, 0.0);
    for (var i = 0; i < 5; i++) {
      final x = srcPts[i].dx, y = srcPts[i].dy;
      final tgt = _arcfaceDst[i];
      final rows = <List<double>>[
        [x, -y, 1.0, 0.0],
        [y, x, 0.0, 1.0],
      ];
      for (var k = 0; k < 2; k++) {
        final row = rows[k];
        for (var a = 0; a < 4; a++) {
          for (var b = 0; b < 4; b++) {
            n[a][b] += row[a] * row[b];
          }
          r[a] += row[a] * tgt[k];
        }
      }
    }
    final sol = _solve4(n, r); // [a, b, tx, ty]
    final a = sol[0], b = sol[1], tx = sol[2], ty = sol[3];
    final det = a * a + b * b;

    final out = img.Image(width: _inputSize, height: _inputSize);
    for (var oy = 0; oy < _inputSize; oy++) {
      for (var ox = 0; ox < _inputSize; ox++) {
        // Inverse similarity: output pixel -> source pixel.
        final dx = ox - tx, dy = oy - ty;
        final sx = (a * dx + b * dy) / det;
        final sy = (-b * dx + a * dy) / det;
        final px = _bilinear(src, sx, sy);
        out.setPixelRgb(ox, oy, px[0], px[1], px[2]);
      }
    }
    return out;
  }

  // Bilinear sample of [src] at fractional (sx, sy), edge-clamped, as [r, g, b].
  List<int> _bilinear(img.Image src, double sx, double sy) {
    final x0 = sx.floor(), y0 = sy.floor();
    final fx = sx - x0, fy = sy - y0;
    num chan(int xx, int yy, int c) {
      xx = xx.clamp(0, src.width - 1);
      yy = yy.clamp(0, src.height - 1);
      final p = src.getPixel(xx, yy);
      return c == 0 ? p.r : (c == 1 ? p.g : p.b);
    }

    final out = <int>[];
    for (var c = 0; c < 3; c++) {
      final top = chan(x0, y0, c) * (1 - fx) + chan(x0 + 1, y0, c) * fx;
      final bot = chan(x0, y0 + 1, c) * (1 - fx) + chan(x0 + 1, y0 + 1, c) * fx;
      out.add((top * (1 - fy) + bot * fy).round().clamp(0, 255));
    }
    return out;
  }

  // Gauss-Jordan solve of a 4x4 system with partial pivoting.
  List<double> _solve4(List<List<double>> a, List<double> b) {
    const n = 4;
    final m = List.generate(n, (i) => [...a[i], b[i]]);
    for (var col = 0; col < n; col++) {
      var piv = col;
      for (var row = col + 1; row < n; row++) {
        if (m[row][col].abs() > m[piv][col].abs()) piv = row;
      }
      final tmp = m[col];
      m[col] = m[piv];
      m[piv] = tmp;
      final d = m[col][col];
      for (var j = col; j <= n; j++) {
        m[col][j] /= d;
      }
      for (var row = 0; row < n; row++) {
        if (row == col) continue;
        final f = m[row][col];
        for (var j = col; j <= n; j++) {
          m[row][j] -= f * m[col][j];
        }
      }
    }
    return [for (var i = 0; i < n; i++) m[i][n]];
  }

  img.Image _squareCrop(img.Image src, DetectedFace face) {
    final box = face.boundingBox;
    final cx = box.left + box.width / 2;
    final cy = box.top + box.height / 2;
    // 1.1x padding around the detected box, snapped to a square so the
    // resize to 112x112 doesn't squash a non-square crop.
    final side = math.max(box.width, box.height) * 1.1;
    final half = side / 2;

    var left = (cx - half).toInt();
    var top = (cy - half).toInt();
    var width = side.toInt();
    var height = side.toInt();

    if (left < 0) {
      width += left;
      left = 0;
    }
    if (top < 0) {
      height += top;
      top = 0;
    }
    if (left + width > src.width) width = src.width - left;
    if (top + height > src.height) height = src.height - top;

    return img.copyCrop(src, x: left, y: top, width: width, height: height);
  }

  // NHWC RGB, normalized to [-1, 1] via (pixel - 127.5) / 127.5 — the same
  // normalization insightface's blobFromImages applies before feeding the
  // server's ONNX (input_mean=input_std=127.5, swapRB=True).
  List<List<List<List<double>>>> _toNHWCNested(img.Image src) {
    return [
      List.generate(_inputSize, (y) {
        return List.generate(_inputSize, (x) {
          final p = src.getPixel(x, y);
          return [
            (p.r - 127.5) / 127.5,
            (p.g - 127.5) / 127.5,
            (p.b - 127.5) / 127.5,
          ];
        });
      }),
    ];
  }

  Float32List _l2Normalize(Float32List v) {
    var sumSq = 0.0;
    for (final x in v) {
      sumSq += x * x;
    }
    final norm = math.sqrt(sumSq) + 1e-12;
    final out = Float32List(v.length);
    for (var i = 0; i < v.length; i++) {
      out[i] = v[i] / norm;
    }
    return out;
  }

  Future<void> close() async {
    _interpreter?.close();
    _interpreter = null;
  }
}
