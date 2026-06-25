# Faro — Flutter app

Cliente móvil del experimento 004. Reconoce rostros calculando el embedding directamente en el dispositivo con MobileFaceNet (TFLite) y consulta al backend con sólo el vector de 512 floats. La foto nunca sale del teléfono.

## Build

```
flutter pub get
flutter run
```

Necesitas un backend Faro accesible. En el primer arranque la app pide URL, usuario y contraseña; los guarda en el almacén seguro del sistema (Keychain en iOS, EncryptedSharedPreferences en Android).

URLs típicas para el backend en dev:
- **Android emulator:** `http://10.0.2.2:8000` (el emu rutea a localhost del host)
- **iOS simulator:** `http://localhost:8000`
- **Dispositivo físico en LAN:** `http://<ip-de-tu-mac>:8000`

## Layout

```
lib/
├── main.dart                  # Entry + bootstrap (carga credenciales)
├── api/
│   ├── credentials.dart       # flutter_secure_storage wrapper
│   └── api_client.dart        # dio + Basic Auth
├── pages/
│   ├── settings_page.dart     # Primer arranque: URL + usuario + pass
│   └── home_page.dart         # Probe /healthz + /v1/models (cambia en 004.5+)
assets/
└── models/                    # mobilefacenet.tflite (bundleado en 004.7)
```

## Modelo de embedding

`assets/models/mobilefacenet.tflite` (13 MB) sale de convertir el mismo `w600k_mbf.onnx` que corre en el servidor. La conversión y el sanity check se reproducen con:

```
.venv/bin/python scripts/convert_mobilefacenet_to_tflite.py
```

El script falla si el coseno entre ONNX y TFLite cae por debajo de 0.999.

## Estado por punto

- ✅ **004.4** — scaffolding + credenciales + probe del backend
- ✅ **004.5** — cámara + preview
- ✅ **004.6** — detección de rostro con ML Kit
- ✅ **004.7** — embedding on-device con tflite_flutter
- ✅ **004.8** — POST al endpoint `/v1/recognize-embedding`
- ✅ **004.9** — voz con flutter_tts
- 🟡 **004.10** — smoke E2E (offline OK; teléfono pendiente del usuario)
- ✅ **004.11** — Learning Card cerrada

## Alineación 5-puntos (experimento 005)

El 004 cerró con un hallazgo: el crop por bounding box no alinea el rostro como
sí hace el servidor, y eso tira el reconocimiento del path desplegado de 0.61 a
0.27 (por debajo del umbral 0.45). El 005 lo cierra:

- `face/face_detector.dart` activa `enableLandmarks: true` y expone los 5
  puntos ArcFace (ojos, nariz, comisuras) en `DetectedFace.landmarks5`.
- `face/embedder.dart` reemplaza el crop cuadrado por `_alignNormCrop`: una
  transformación de similitud (mínimos cuadrados) a la plantilla canónica
  `arcface_dst` + warp bilineal a 112×112. Replica el `norm_crop` de
  InsightFace que corre el servidor. Si ML Kit no devuelve los 5 puntos
  (p.ej. perfil), cae al crop cuadrado de antes.
- `face/face_overlay.dart` dibuja los 5 landmarks en rojo sobre el rostro —
  ayuda visual para verificar en el teléfono que caen donde deben.

Validado offline (`scripts/smoke_recognize_embedding.py`): la fila desplegada
sube de **0.27 → 0.61**, y el warp en Dart reproduce el de skimage a cos ≥ 0.999.
**Pendiente:** medirlo en hardware real (los landmarks de ML Kit, no los de
InsightFace, son la variable que el smoke offline no puede ejercitar). Ver
[experimento 005](../experiments/005-ondevice-alignment/).
