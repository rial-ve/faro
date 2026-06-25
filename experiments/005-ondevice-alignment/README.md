# Experimento 005 — Alineación 5-puntos on-device

**Estado:** ✅ Validado (offline y en hardware real)
**Periodo:** 2026-06
**Depende de:** experimento 004 (app Flutter con embedding on-device)
**Hereda:** la fila 3 del smoke del 004 como ancla — el path desplegado a 0.27
**Desbloquea:** experimento 006 (LLM + match + store on-device, offline)

## Resumen

El 004 dejó la app cerrando como sistema pero con un fallo medido: el teléfono
recorta la cara con un bounding box cuadrado, el servidor la alinea con 5
puntos. Esa diferencia de preprocesado tira la fila desplegada (enrolar vía el
form web del 002, reconocer desde la app) a **0.27**, por debajo del umbral
0.45 — la app diría "no reconozco a esta persona" sobre alguien que sí está
enrolado.

005 replica el `norm_crop` de InsightFace en el dispositivo: ML Kit aporta los
5 landmarks, y `embedder.dart` estima una transformación de similitud a la
plantilla canónica `arcface_dst` y warpea a 112×112 antes de MobileFaceNet.

## Cartas

- [Test Card](./test-card.md) — la hipótesis y el plan (escrita antes de implementar)
- [Learning Card](./learning-card.md) — observaciones, decisión, siguientes pasos (al cierre)

## Resultado en hardware (iPhone 15, iOS 26.5)

Persona enrolada server-side vía 002, reconocida desde la app:

| Captura                                              | similitud | veredicto |
|------------------------------------------------------|-----------|-----------|
| **Selfie en vivo** (foto nueva, landmarks de ML Kit) | **0.594** | match ✅ |
| Foto exacta de enrolación (vía galería)              | 0.966     | match ✅ |

El 0.594 en vivo es consistente con el 0.61 que el smoke offline predijo para
otra foto de la misma persona. Los landmarks de ML Kit resultaron lo bastante
buenos; el plan B (detector ONNX) queda descartado por ahora.

## Evidencia

### 005.2 — Validación offline (antes de tocar Dart)

Dos comprobaciones con `(yo.jpg, yo2.jpg)`, el mismo par del 004:

1. **¿La alineación cierra el gap?** Sobre la fila desplegada (server-enroll vs
   phone-recognize):

   | preprocesado del teléfono | coseno  | veredicto (umbral 0.45) |
   |---------------------------|---------|-------------------------|
   | bbox crop (004)           | +0.2737 | no match ❌             |
   | **5-pt norm_crop (005)**  | **+0.6064** | **match ✅**        |

   La alineación no solo supera el umbral: recupera la fila hasta el baseline
   server↔server (+0.6064).

2. **¿Mi implementación en Dart será fiel?** El `norm_crop` de InsightFace usa
   SVD (Umeyama); en Dart se implementa como mínimos cuadrados lineales de la
   transformación de similitud, sin SVD. Comparados sobre las fixtures:

   ```
   cos(skimage norm_crop, linear-LS warp) = 0.999853  (yo.jpg)
                                            0.999925  (yo2.jpg)
   ```

   El residuo es solo redondeo de muestreo bilineal. El port a Dart es fiel.

Reproducible con `scripts/smoke_recognize_embedding.py` (matriz de 5 filas).

### Cerrados

| Punto | Entregable                                                                   | Commit |
|-------|-------------------------------------------------------------------------------|--------|
| 005.1 | Test Card publicada + scaffolding del experimento                            | _esta_ |
| 005.2 | Validación offline: alineación cierra el gap (0.27→0.61), warp Dart ≡ skimage | _esta_ |
| 005.3 | `face_detector.dart`: landmarks activados + 5 puntos en `DetectedFace`        | _esta_ |
| 005.4 | `embedder.dart`: `_alignNormCrop` con fallback al crop cuadrado              | _esta_ |
| 005.5 | smoke con path alineado + fila desplegada 004 vs 005 lado a lado             | _esta_ |

### Cerrados en hardware

- **005.6** ✅ — Medición en iPhone 15 (iOS 26.5): selfie en vivo **0.594**, foto
  de enrolación **0.966**, ambos match. Además se descubrió y arregló un bug de
  orientación EXIF en el camino de la cámara (`captured_image.dart`).
- **005.7** ✅ — Learning Card cerrada.
