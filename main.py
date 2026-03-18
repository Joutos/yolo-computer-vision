import cv2
from ultralytics import YOLO
import numpy as np

# Carrega o modelo YOLOv8 (médio)
model = YOLO('yolov8m.pt')

# Abre a webcam (0 = padrão)
stream = cv2.VideoCapture(0)

# Define seed para cores consistentes
np.random.seed(42)

# Gera cores aleatórias para até 80 classes
cores = np.random.randint(0, 255, size=(80, 3), dtype="uint8")

# Dicionário para armazenar histórico de posições dos objetos
historicos = {}

# Quantidade de frames usados para suavização
MEMORIA = 10 

# Loop principal
while True:
    # Captura frame da webcam
    grabbed, frame = stream.read()
    if not grabbed:
        break

    # Faz detecção + rastreamento (tracking)
    results = model.track(frame, persist=True, verbose=False)

    # Lista de IDs detectados no frame atual
    ids_atuais = []

    # Percorre resultados
    for r in results:
        # Verifica se há boxes e IDs
        if r.boxes is not None and r.boxes.id is not None:

            # Coordenadas das caixas
            boxes = r.boxes.xyxy.cpu().numpy()

            # IDs únicos dos objetos
            ids = r.boxes.id.int().cpu().numpy()

            # Classes dos objetos
            clss = r.boxes.cls.int().cpu().numpy()

            # Confiança das detecções
            confs = r.boxes.conf.cpu().numpy()

            # Loop por objeto detectado
            for box, obj_id, cls, conf in zip(boxes, ids, clss, confs):

                # Guarda ID atual
                ids_atuais.append(obj_id)

                # Cria histórico se não existir
                if obj_id not in historicos:
                    historicos[obj_id] = []

                # Adiciona box ao histórico
                historicos[obj_id].append(box)

                # Mantém apenas os últimos N frames
                if len(historicos[obj_id]) > MEMORIA:
                    historicos[obj_id].pop(0)

                # Suaviza coordenadas com média
                coords_suaves = np.mean(historicos[obj_id], axis=0).astype(int)
                x1, y1, x2, y2 = coords_suaves

                # Define cor baseada na classe
                cor_bgr = [int(c) for c in cores[cls]]

                # Nome da classe (ex: person, car)
                nome_obj = model.names[cls]

                # Desenha retângulo
                cv2.rectangle(frame, (x1, y1), (x2, y2), cor_bgr, 2)

                # Texto com nome + confiança
                label = f"{nome_obj} ({conf:.2%})"

                # Calcula tamanho do texto
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

                # Fundo do texto
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), cor_bgr, -1)

                # Desenha texto
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Remove objetos que não aparecem mais
    ids_para_remover = [idx for idx in historicos if idx not in ids_atuais]
    for idx in ids_para_remover:
        del historicos[idx]

    # Mostra frame na tela
    cv2.imshow("Detecção", frame)

    # Sai ao pressionar "q"
    if cv2.waitKey(1) == ord("q"):
        break

# Libera câmera
stream.release()

# Fecha janelas
cv2.destroyAllWindows()