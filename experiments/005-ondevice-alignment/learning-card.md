# Learning Card — 005 Alineación 5-puntos on-device

**Periodo:** 2026-06
**Estado:** ✅ Validado (offline y en hardware real)

## Creíamos que

El reconocimiento del path desplegado fallaba por el **preprocesado**, no por el
modelo: el teléfono recortaba la cara con un bounding box cuadrado, mientras el
servidor la alineaba a una plantilla canónica con 5 puntos (`norm_crop` de
InsightFace). El 004 lo midió: sobre la misma foto, esa diferencia costaba ~0.44
de coseno, y la fila desplegada (enrolar en el servidor vía el form web del 002,
reconocer desde la app) caía a **0.27** — por debajo del umbral 0.45.

Hipótesis: replicar `norm_crop` en el dispositivo (landmarks de ML Kit +
transformación de similitud a `arcface_dst`) sube esa fila por encima de 0.45
sin tocar el modelo ni el umbral.

## Observamos que

### Offline — la alineación cierra el gap por completo

`scripts/smoke_recognize_embedding.py`, par `(yo.jpg, yo2.jpg)`:

| Fila desplegada (server-enroll vs phone-recognize) | coseno  | veredicto |
|----------------------------------------------------|---------|-----------|
| bbox crop (004)                                    | +0.2737 | no match ❌ |
| **5-pt norm_crop (005)**                           | **+0.6064** | match ✅ |

No solo supera el umbral: recupera la fila hasta el baseline server↔server.

### Offline — el warp en Dart es fiel al de skimage

El `norm_crop` de InsightFace usa SVD (Umeyama). En Dart se implementó como
mínimos cuadrados lineales de la transformación de similitud, sin SVD. Sobre las
fixtures, los embeddings de ambos crops coinciden a:

```
cos(skimage norm_crop, linear-LS warp) = 0.999853  (yo.jpg)
                                          0.999925  (yo2.jpg)
```

El residuo es solo redondeo de muestreo bilineal.

### Hardware real — iPhone 15, iOS 26.5

La medición que el 004 no pudo hacer (sin teléfono en el loop) y que el smoke
offline no podía cubrir (los `kps` de InsightFace son un proxy de los landmarks
de ML Kit). Persona enrolada server-side vía 002, reconocida desde la app:

| Captura                                              | similitud | veredicto |
|------------------------------------------------------|-----------|-----------|
| **Selfie en vivo** (foto nueva, landmarks de ML Kit) | **0.594** | match ✅ |
| Foto exacta de enrolación (vía galería)              | 0.966     | match ✅ |

El selfie en vivo —el caso de uso real— da **0.594**, consistentísimo con el
0.61 que el smoke offline predijo para otra foto de la misma persona. Los 5
puntos rojos dibujados sobre el rostro caían limpios en ojos, nariz y comisuras.

### El camino de captura tenía un bug de orientación

Aparte de la alineación, el reconocimiento desde la **cámara** fallaba con "No se
detectó ningún rostro" mientras la **galería** funcionaba. Causa: las fotos de la
cámara del iPhone llevan rotación en EXIF; `InputImage.fromFilePath` de ML Kit no
la aplica, así que ML Kit veía una cara tumbada y no detectaba nada. Se arregló
normalizando la orientación una sola vez al capturar (`captured_image.dart`:
decode → `bakeOrientation` → re-encode a un temp upright), de modo que el detector
y el embedder operan sobre la misma imagen derecha.

## Aprendimos que

1. **Los landmarks de ML Kit son lo bastante buenos.** Era el único riesgo que el
   smoke offline no podía cerrar: usaba los `kps` de InsightFace como proxy. El
   0.594 en vivo, casi idéntico al 0.61 offline, lo confirma. No hizo falta un
   detector de landmarks más fiel (SCRFD por ONNX), que era el plan B.

2. **El preprocesado vive en dos sitios, y ambos importan.** El 004 enseñó que
   "mismo modelo AND mismo preprocesado → mismo embedding". El 005 añade un
   matiz: el preprocesado incluye la **orientación de la imagen**, no solo el
   crop. La cámara y la galería entran por caminos distintos; normalizar en el
   punto de captura los unifica.

3. **Validar en hardware revela lo que ningún smoke ve.** El bug de orientación
   de la cámara no existía en el path offline (Python con `exif_transpose`) ni en
   la galería. Solo apareció con la cámara real del dispositivo. La regla del 004
   —"incluir siempre la fila del despliegue real"— se extiende: algunas filas
   solo se pueden correr en el teléfono.

## Por lo tanto

### Habilitado

- **El path on-device de reconocimiento queda validado de extremo a extremo** en
  un teléfono físico: detección (ML Kit) → alineación 5-puntos (`norm_crop` en
  Dart) → embedding (MobileFaceNet TFLite) → match (servidor) → frase (servidor).
- **El smoke offline gatea regresiones de alineación** sin teléfono ni servidor.

### Lo que sigue corriendo en el servidor (y por qué importa)

Reconocer funciona, pero **el match, la frase del LLM y el store de personas
siguen en el servidor**. El producto se concibió para funcionar **sin conexión**
—un asistente de memoria no puede depender de Internet en un hospital o un pueblo
remoto— así que esto es un sustituto temporal, no el destino.

### Tareas pendientes (heredadas a 006)

- **Experimento 006 — todo on-device, offline.** Mover al teléfono: (1) store de
  personas en SQLite local, (2) match por coseno en Dart (trivial, espeja
  `app/persons/store.py`), (3) el LLM de la frase vía ExecuTorch o llama.cpp por
  FFI. Con eso, cámara → voz sin que nada salga del dispositivo ni necesite red.
- **Limpiar duplicados de enrolación.** El `persons.json` de prueba tiene 4
  "Rodolfo" (auto-enrolados durante el desarrollo del 002). Cosmético; se borran
  con `DELETE /v1/persons/{id}`.

### Descartado (con razón)

- **Cambiar ML Kit por un detector de landmarks ONNX.** Era el plan B si ML Kit
  resultaba demasiado ruidoso. El 0.594 en vivo lo hace innecesario por ahora.
