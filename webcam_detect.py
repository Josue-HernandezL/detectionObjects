import cv2
import argparse
import time
from ultralytics import YOLO
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Detección de objetos en tiempo real con YOLOv8 (optimizado + stats)")
    parser.add_argument("--model", default="yolov8s.pt", help="Modelo YOLOv8 (yolov8s.pt por defecto para más calidad que nano sin saturar)")
    parser.add_argument("--conf", type=float, default=0.5, help="Confianza mínima para mostrar detecciones")
    parser.add_argument("--device", default="", help="Dispositivo (vacío=auto, 'cpu', 'cuda', 'cuda:0')")
    parser.add_argument("--width", type=int, default=1280, help="Ancho de captura webcam")
    parser.add_argument("--height", type=int, default=720, help="Alto de captura webcam")
    parser.add_argument("--save", action="store_true", help="Guardar frame anotado al pulsar 's'")
    parser.add_argument("--output-dir", default="capturas", help="Directorio donde guardar capturas")
    parser.add_argument("--show-classes", action="store_true", help="Muestra listado de clases y sale")
    parser.add_argument("--sample-rate", type=int, default=1, help="Inferencia cada N frames (2 o 3 reduce carga)")
    parser.add_argument("--scale", type=float, default=1.0, help="Escala de reducción antes de inferir (0.75, 0.5)")
    parser.add_argument("--max-classes", type=int, default=5, help="Número máximo de clases distintas a mostrar en overlay")
    parser.add_argument("--show-empty", action="store_true", help="Mostrar 'Sin detecciones' cuando no haya objetos")
    return parser.parse_args()

def main():
    args = parse_args()

    model = YOLO(args.model)

    if args.show_classes:
        names = model.model.names
        print(f"Total clases: {len(names)}")
        for i, n in names.items():
            print(f"{i}: {n}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam. Verifica permisos y dispositivo.")

    # Ajustes opcionales (puedes comentar si falla en tu hardware)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("Presiona 'q' para salir | 's' para guardar captura (si --save)")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    frame_id = 0
    last_annotated = None
    last_counts = {}
    fps = 0.0
    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame no capturado, saliendo...")
            break
        # Decidir si inferir este frame según sample-rate
        do_infer = (frame_id % args.sample_rate == 0)
        if do_infer:
            infer_frame = frame
            if args.scale != 1.0:
                infer_frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_LINEAR)
            results = model.predict(source=infer_frame, conf=args.conf, device=args.device or None, verbose=False)
            annotated = results[0].plot()
            # Si se escaló, redimensionar anotado al tamaño original para mostrar
            if args.scale != 1.0:
                annotated = cv2.resize(annotated, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            last_annotated = annotated
            # Contar clases detectadas
            boxes = results[0].boxes
            names = model.model.names
            counts = {}
            if boxes is not None and boxes.cls is not None:
                for cls_id in boxes.cls.tolist():
                    cls_name = names.get(int(cls_id), str(cls_id))
                    counts[cls_name] = counts.get(cls_name, 0) + 1
            last_counts = counts
            # Actualizar FPS (basado en tiempos de inferencia)
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = (fps * 0.9) + (0.1 * (1.0 / dt))  # suavizado exponencial
        annotated_frame = last_annotated if last_annotated is not None else frame

        # Dibujar overlay de FPS y conteo
        overlay = annotated_frame
        y0 = 25
        cv2.putText(overlay, f"FPS: {fps:.1f}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        y = y0 + 25
        if last_counts:
            # Ordenar por cantidad desc
            for i, (cls_name, cnt) in enumerate(sorted(last_counts.items(), key=lambda x: -x[1])[:args.max_classes]):
                cv2.putText(overlay, f"{cls_name}: {cnt}", (10, y + i*20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        elif args.show_empty:
            cv2.putText(overlay, "Sin detecciones", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 1)

        cv2.imshow('Detección YOLOv8', overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s') and args.save and last_annotated is not None:
            out_path = Path(args.output_dir) / f"frame_{frame_id:06d}.jpg"
            cv2.imwrite(str(out_path), annotated_frame)
            print(f"Guardado {out_path}")
        frame_id += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
