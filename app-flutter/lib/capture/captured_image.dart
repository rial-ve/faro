import 'dart:io';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

class CapturedImage {
  final Uint8List bytes;
  final int width;
  final int height;
  // ML Kit and tflite preprocessing both read from a file path, so we keep
  // a path alongside the raw bytes. After normalization below, this points to
  // an upright temp file, not image_picker's original.
  final String path;

  const CapturedImage({
    required this.bytes,
    required this.width,
    required this.height,
    required this.path,
  });

  // Normalize EXIF orientation once, at capture time, and persist an upright
  // copy. iOS camera JPEGs store the pixels sideways with an EXIF rotation tag;
  // ML Kit's InputImage.fromFilePath does not apply that tag, so it sees a
  // rotated face and detects nothing. Baking the orientation here means both
  // the detector (reads `path`) and the embedder (decodes `bytes`) operate on
  // the same upright image, and the landmark coordinates line up with the
  // pixels the embedder warps.
  static Future<CapturedImage> fromPickedFile(String path, Uint8List bytes) async {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      // Couldn't decode — hand back the raw bytes rather than crash.
      return CapturedImage(bytes: bytes, width: 0, height: 0, path: path);
    }

    final upright = img.bakeOrientation(decoded);
    final jpg = img.encodeJpg(upright, quality: 90);

    final dir = await getTemporaryDirectory();
    final outPath =
        '${dir.path}/faro_capture_${DateTime.now().millisecondsSinceEpoch}.jpg';
    await File(outPath).writeAsBytes(jpg, flush: true);

    return CapturedImage(
      bytes: Uint8List.fromList(jpg),
      width: upright.width,
      height: upright.height,
      path: outPath,
    );
  }
}
