# Test Card — 005 Alineación 5-puntos on-device

## Hipótesis

**Creemos que** el reconocimiento del path desplegado falla hoy no por el modelo
sino por el **preprocesado**: el teléfono recorta la cara con un bounding box
cuadrado, mientras el servidor la **alinea** a una plantilla canónica con 5
puntos (`norm_crop` de InsightFace) antes de calcular el embedding. El
experimento 004 lo dejó medido: sobre la misma foto, esa diferencia cuesta
~0.44 de coseno, y la fila desplegada (enrolar en el servidor vía el form web
del 002, reconocer desde la app) cae a **0.27** — por debajo del umbral 0.45.

**Creemos que** replicar ese `norm_crop` en el dispositivo — pidiendo a ML Kit
los landmarks que ya sabe dar (`enableLandmarks: true`) y aplicando una
transformación de similitud a los puntos canónicos `arcface_dst` — sube esa
fila por encima de 0.45 sin tocar el modelo ni bajar el umbral.

Es una sola hipótesis: **mismo modelo AND mismo preprocesado → mismo embedding.**
El 004 validó la primera mitad (`cos(onnx, tflite) = 1.000000`); 005 cierra la
segunda.

## Verificación

**Para verificarlo**, ejecutaremos estos puntos. Cada uno es un commit, en orden:

| Punto  | Entregable                                                                          |
|--------|--------------------------------------------------------------------------------------|
| 005.1  | Esta Test Card + scaffolding del experimento                                         |
| 005.2  | Validación offline de la matemática: `norm_crop` cierra la fila desplegada, y la implementación lineal por mínimos cuadrados (la que irá en Dart) ≡ skimage a `cos ≥ 0.999` |
| 005.3  | `face_detector.dart`: `enableLandmarks: true` + exponer los 5 puntos en `DetectedFace` |
| 005.4  | `embedder.dart`: `_alignNormCrop` (similitud por mínimos cuadrados + warp bilineal), con fallback al crop cuadrado cuando falten landmarks |
| 005.5  | `scripts/smoke_recognize_embedding.py`: añadir el path alineado y la fila desplegada para 004 vs 005 lado a lado |
| 005.6  | Medición en hardware real: tap → voz cronometrado + fila desplegada ≥ 0.5 sobre persona enrolada vía 002 |
| 005.7  | Learning Card                                                                        |

## Mediciones

**Mediremos:**

| Métrica                                                          | Cómo                                                                 |
|------------------------------------------------------------------|----------------------------------------------------------------------|
| Fila desplegada (server-enroll vs phone-recognize) con bbox vs align | `scripts/smoke_recognize_embedding.py`, matriz de 5 filas           |
| Fidelidad del warp Dart vs `norm_crop` de skimage               | Coseno entre embeddings de ambos crops sobre la misma foto           |
| Reconocimiento real en hardware                                  | Persona enrolada vía 002, reconocida desde la app en un teléfono físico |
| Latencia tap → voz, desglosada (detección, embed, red, TTS)     | `Stopwatch` ya instrumentado en `home_page.dart`, sobre 10 ejecuciones |
| Calidad de los landmarks de ML Kit vs los de InsightFace        | Inspección visual de los 5 puntos dibujados sobre el rostro en la app |

## Criterio de éxito

**Tendremos razón si:**

- **Fila desplegada ≥ 0.5** en el smoke offline con el path alineado (era 0.27).
- **El warp en Dart reproduce `norm_crop`** a `cos ≥ 0.999` sobre las fixtures.
- **En hardware real**, una persona enrolada vía 002 se reconoce desde la app
  con similitud > 0.45 y el teléfono dice su nombre y relación en voz alta.
- **La latencia tap → voz no empeora de forma perceptible** respecto al 004 —
  el warp es O(112×112) y debería costar pocos ms.
- **El umbral sigue en 0.45.** El éxito no puede depender de relajar el filtro.

## Criterio de invalidación

**Lo descartamos (o re-scopeamos) si:**

- **La fila desplegada en hardware se queda por debajo de 0.45** pese a alinear.
  Eso señalaría que los landmarks de ML Kit son demasiado ruidosos o están en
  un frame distinto (orientación EXIF, naming subject-relative) respecto a los
  de InsightFace, y el siguiente paso sería un detector de landmarks on-device
  más fiel (p.ej. el propio SCRFD por ONNX) en vez de ML Kit.
- **El warp introduce un coste de latencia perceptible** (> ~200 ms en gama
  media). Mitigación conocida: mover el bucle de muestreo a un `isolate` o a
  acceso por buffer en vez de `getPixel`.

Riesgo residual asumido: el smoke offline no puede ejercitar los landmarks de
ML Kit (no hay ML Kit en Python). Usa los `kps` de InsightFace como proxy. Por
eso el punto 005.6 — la medición en teléfono — es el que de verdad cierra la
carta, igual que la fila 3 cerró el 004.
