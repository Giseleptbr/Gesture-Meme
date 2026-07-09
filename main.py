import cv2
import numpy as np
from collections import deque, Counter
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── Modelo ──────────────────────────────────────────────────────
MODEL_PATH = "holistic_landmarker.task"
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HolisticLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_face_detection_confidence=0.5,
    min_face_landmarks_confidence=0.5,
    min_pose_detection_confidence=0.5,
    min_pose_landmarks_confidence=0.5,
    min_hand_landmarks_confidence=0.5,
    output_face_blendshapes=True,
)
landmarker = vision.HolisticLandmarker.create_from_options(options)

# ── Memes ───────────────────────────────────────────────────────
MEMES = {
    "gato_ameacado":     cv2.imread("memes/gato_ameacado.jpeg"),
    "gato_desviando":    cv2.imread("memes/gato_desviando.jpeg"),
    "gato_incredulo":    cv2.imread("memes/gato_incredulo.jpeg"),
    "gato_lambedor":     cv2.imread("memes/gato_lambedor.jpeg"),
    "gato_pistola":      cv2.imread("memes/gato_pistola.jpeg"),
    "gato_programiaudor":cv2.imread("memes/gato_programiaudor.jpeg"),
    "gato_rindo":        cv2.imread("memes/gato_rindo.jpeg"),
    "gato_vou_me_matar": cv2.imread("memes/gato_vou_me_matar.jpeg"),
    "macaco_desconfiado":cv2.imread("memes/macaco_desconfiado.jpeg"),
    "macaco_preocupado": cv2.imread("memes/macaco_preocupado.jpeg"),
    "macaco_sapeca":     cv2.imread("memes/macaco_sapeca.jpeg"),
    "perro_assustado":   cv2.imread("memes/perro_assustado.jpeg"),
    "perro_envergonhado":cv2.imread("memes/perro_envergonhado.jpeg"),
    "default":           cv2.imread("memes/default.png"),
}

historico = deque(maxlen=15)

# ── Helpers ─────────────────────────────────────────────────────
def p(lms, idx):
    return lms[idx].x, lms[idx].y

def blendshape_score(blendshapes, name):
    for b in blendshapes:
        if b.category_name == name:
            return b.score
    return 0.0

def detectar_gesto(pose, face, left_hand, right_hand, blendshapes):
    if not pose:
        return "gato_programiaudor"

    nariz_x,  nariz_y   = p(pose, 0)
    lombro_x, lombro_y  = p(pose, 11)
    rombro_x, rombro_y  = p(pose, 12)
    lmao_x,   lmao_y    = p(pose, 15)
    rmao_x,   rmao_y    = p(pose, 16)
    lorelha_x, lorelha_y = p(pose, 7)
    rorelha_x, rorelha_y = p(pose, 8)

    mid_ombro_y = (lombro_y + rombro_y) / 2
    dist_maos   = np.hypot(rmao_x - lmao_x, rmao_y - lmao_y)
    dist_r_nariz = np.hypot(rmao_x - nariz_x, rmao_y - nariz_y)
    dist_l_nariz = np.hypot(lmao_x - nariz_x, lmao_y - nariz_y)

    # 1. BOCA ABERTA → gato_incredulo
    if blendshapes:
        if blendshape_score(blendshapes, "jawOpen") > 0.45:
            return "gato_incredulo"

    # 2. FACE LANDMARKS
    if face and len(face) >= 264:
        nariz_f_x, nariz_f_y = p(face, 1)
        testa_x,   testa_y   = p(face, 10)
        olho_esq_x, _        = p(face, 33)
        olho_dir_x, _        = p(face, 263)
        mid_olhos_x = (olho_esq_x + olho_dir_x) / 2

        # Cabeça inclinada para frente → gato_vou_me_matar
        incl = nariz_f_y - testa_y
        if incl > 0.28:
            return "gato_vou_me_matar"

        # Cabeça virada para direita → macaco_desconfiado
        # diff positivo = nariz à direita dos olhos = virou p/ direita
        if nariz_f_x > mid_olhos_x + 0.03:
            return "macaco_desconfiado"

    # 3. MACACO_SAPECA: ponta do indicador direito perto do nariz
    if right_hand:
        tip_x, tip_y = p(right_hand, 8)   # ponta do indicador
        dist_tip_nariz = np.hypot(tip_x - nariz_x, tip_y - nariz_y)
        if dist_tip_nariz < 0.12:
            return "macaco_sapeca"

    # 4. PERRO_ASSUSTADO: mão direita na testa (acima do nariz, perto)
    if right_hand and dist_r_nariz < 0.18 and rmao_y < nariz_y:
        return "perro_assustado"

    # 5. PERRO_ENVERGONHADO: mão direita na boca (abaixo do nariz, perto)
    if right_hand and dist_r_nariz < 0.55 and rmao_y >= nariz_y and dist_l_nariz < 0.55:
        return "perro_envergonhado"

    # 6. MACACO_PREOCUPADO: ambas as mãos atrás/acima das orelhas
    if lmao_y < lorelha_y and rmao_y < rorelha_y:
        return "macaco_preocupado"

    # 7. GATO_AMEACADO: ambas as mãos bem acima dos ombros
    if lmao_y < lombro_y - 0.10 and rmao_y < rombro_y - 0.10:
        return "gato_ameacado"

    # 8. GATO_PISTOLA: punho direito fechado esticado, mão esq ausente
    if right_hand and not left_hand and rmao_y < mid_ombro_y:
        tip_x, tip_y     = p(right_hand, 8)
        wrist_x, wrist_y = p(right_hand, 0)
        if np.hypot(tip_x - wrist_x, tip_y - wrist_y) < 0.15:
            return "gato_pistola"

    # 9. GATO_RINDO: só mão direita levantada
    if rmao_y < rombro_y - 0.08 and lmao_y > lombro_y:
        return "gato_rindo"

    # 10. GATO_INCREDULO fallback: só mão esquerda levantada
    if lmao_y < lombro_y - 0.08 and rmao_y > rombro_y:
        return "gato_incredulo"

    # 11. GATO_DESVIANDO: T-pose
    if dist_maos > 0.55 and abs(lmao_y - lombro_y) < 0.12 and abs(rmao_y - rombro_y) < 0.12:
        return "gato_desviando"

    # 12. GATO_LAMBEDOR: ombros desnivelados
    if abs(lombro_y - rombro_y) > 0.10:
        return "gato_lambedor"

    # DEFAULT
    return "gato_programiaudor"

def redimensionar(meme, h, w):
    if meme is None or meme.size == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    return cv2.resize(meme, (w, h))

# ── Loop principal ──────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("🎭 Gesture Meme rodando! Pressione Q para sair.")

timestamp_ms = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    timestamp_ms += 33

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect_for_video(mp_image, timestamp_ms)

    pose_lms = res.pose_landmarks if res.pose_landmarks else None
    face_lms = res.face_landmarks if res.face_landmarks else None
    lh_lms   = res.left_hand_landmarks if res.left_hand_landmarks else None
    rh_lms   = res.right_hand_landmarks if res.right_hand_landmarks else None
    blends   = res.face_blendshapes if res.face_blendshapes else None

    if pose_lms:
        for lmk in pose_lms:
            cx, cy = int(lmk.x * w), int(lmk.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    g = detectar_gesto(pose_lms, face_lms, lh_lms, rh_lms, blends)
    historico.append(g)
    gesto = Counter(historico).most_common(1)[0][0]

    meme_frame = redimensionar(MEMES.get(gesto, MEMES["default"]), h, w)
    tela = np.hstack([meme_frame, frame])

    cv2.putText(tela, f"Meme: {gesto}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

    cv2.imshow("Gesture Meme", tela)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
