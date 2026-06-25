import 'package:flutter/material.dart';

import '../capture/captured_image.dart';
import 'face_detector.dart';

// Draws [face]'s bounding box on top of [image], scaling from the original
// image pixel space to whatever size the widget is laid out at.
class FaceOverlay extends StatelessWidget {
  final CapturedImage image;
  final DetectedFace? face;
  const FaceOverlay({super.key, required this.image, required this.face});

  @override
  Widget build(BuildContext context) {
    return AspectRatio(
      aspectRatio: image.width / image.height,
      child: LayoutBuilder(
        builder: (context, constraints) {
          final scaleX = constraints.maxWidth / image.width;
          final scaleY = constraints.maxHeight / image.height;
          final scale = scaleX < scaleY ? scaleX : scaleY;
          return Stack(
            fit: StackFit.expand,
            children: [
              Image.memory(image.bytes, fit: BoxFit.contain),
              if (face != null)
                Positioned.fromRect(
                  rect: Rect.fromLTWH(
                    face!.boundingBox.left * scale,
                    face!.boundingBox.top * scale,
                    face!.boundingBox.width * scale,
                    face!.boundingBox.height * scale,
                  ),
                  child: Container(
                    decoration: BoxDecoration(
                      border: Border.all(
                        color: Colors.greenAccent,
                        width: 3,
                      ),
                    ),
                  ),
                ),
              // The five ArcFace landmarks that drive the alignment (005). If a
              // dot misses the eye/nose/mouth, that explains a weak match — the
              // visual check the test card calls for.
              if (face?.landmarks5 != null)
                for (final p in face!.landmarks5!)
                  Positioned(
                    left: p.dx * scale - 4,
                    top: p.dy * scale - 4,
                    child: Container(
                      width: 8,
                      height: 8,
                      decoration: const BoxDecoration(
                        color: Colors.redAccent,
                        shape: BoxShape.circle,
                      ),
                    ),
                  ),
            ],
          );
        },
      ),
    );
  }
}
