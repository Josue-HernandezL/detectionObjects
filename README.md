# Detección de Objetos en Webcam (YOLOv8)

Proyecto para usar la webcam de tu laptop con YOLOv8 (Ultralytics) y OpenCV, con opciones de rendimiento, contador de objetos por clase y FPS en pantalla.

## Requisitos
- Python 3.9+ (probado con 3.13)
- Paquetes: `ultralytics`, `opencv-python`

## Instalación
Instala dependencias (si aún no lo hiciste):
```pwsh
"C:/Program Files/Python313/python.exe" -m pip install ultralytics opencv-python
```

## Uso rápido
Inicia detección con modelo equilibrado (`yolov8s.pt`), contador y FPS:
```pwsh
"C:/Program Files/Python313/python.exe" webcam_detect.py
```
Teclas:
- `q`: salir
- `s`: guardar captura anotada (requiere `--save`)

## Solución de problemas
- “No se pudo abrir la webcam”: cierra apps que usen la cámara (Teams/Zoom/Browser) y reintenta.
- Ventana negra o lenta: reduce resolución (`--width 640 --height 480`) o usa `--sample-rate 3 --scale 0.5`.
- Descarga de pesos lenta: es normal la primera vez; se cachea localmente.

## Notas
- La primera ejecución de cada modelo descargará sus pesos automáticamente.
- Presiona `q` para terminar la aplicación.
