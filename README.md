# 🎭 Gesture Meme

Projeto de visão computacional em tempo real que detecta gestos e expressões faciais via webcam e exibe o meme correspondente em split-screen.

## Demonstração

A tela é dividida em dois: à esquerda o meme detectado, à direita a webcam com os landmarks de pose sobrepostos.

## Stack

- **Python 3**
- **OpenCV** (`opencv-python`) — captura e manipulação de frames
- **MediaPipe** (`mediapipe >= 0.10.30`) — detecção holística de pose, face e mãos
- **NumPy** — manipulação de arrays de imagem

## Estrutura

```
gesture_meme/
├── files/
│   ├── memes/
│   │   ├── gato_ameacado.jpeg
│   │   ├── gato_desviando.jpeg
│   │   ├── gato_incredulo.jpeg
│   │   ├── gato_lambedor.jpeg
│   │   ├── gato_pistola.jpeg
│   │   ├── gato_programiaudor.jpeg
│   │   ├── gato_rindo.jpeg
│   │   ├── gato_vou_me_matar.jpeg
│   │   ├── macaco_desconfiado.jpeg
│   │   ├── macaco_preocupado.jpeg
│   │   ├── macaco_sapeca.jpeg
│   │   ├── perro_assustado.jpeg
│   │   ├── perro_envergonhado.jpeg
│   │   └── default.png
│   ├── holistic_landmarker.task   ← modelo MediaPipe (baixar manualmente)
│   ├── main.py
│   └── requirements.txt
```

## Instalação

**1. Clone o repositório e entre na pasta:**
```bash
cd gesture_meme/files
```

**2. Crie e ative o ambiente virtual:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Instale as dependências:**
```bash
pip install -r requirements.txt
```

**4. Baixe o modelo holístico do MediaPipe:**
```bash
curl -L https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task -o holistic_landmarker.task
```

**5. Gere a imagem default (tela preta para estado neutro):**
```bash
python3 -c "import cv2, numpy as np; cv2.imwrite('memes/default.png', np.zeros((480,640,3), dtype='uint8'))"
```

**6. Execute:**
```bash
python3 main.py
```

> **Mac:** permita acesso à câmera em Configurações do Sistema → Privacidade e Segurança → Câmera → Terminal.

Pressione **Q** para sair.

## Gestos mapeados

| Gesto | Meme |
|---|---|
| Neutro / parado | gato_programiaudor 🐱 |
| Boca aberta | gato_incredulo 😮 |
| Cabeça inclinada para frente | gato_vou_me_matar 😔 |
| Cabeça virada para a direita | macaco_desconfiado 🐒 |
| Dedo indicador direito na boca | macaco_sapeca 🐒 |
| Ambas as mãos atrás da cabeça | macaco_preocupado 🐒 |
| Mão direita na testa | perro_assustado 🐶 |
| Ambas as mãos na boca | perro_envergonhado 🐶 |
| Mão direita em soco/punho | gato_pistola 🐱 |
| Só mão direita levantada | gato_rindo 😹 |
| Ambas as mãos acima da cabeça | gato_ameacado 🙀 |
| Braços abertos (T-pose) | gato_desviando 🐱 |
| Ombros desnivelados | gato_lambedor 😛 |

## Como funciona

1. A webcam captura frames em tempo real
2. Cada frame é processado pelo **HolisticLandmarker** do MediaPipe, que detecta simultaneamente:
   - **Pose** (33 landmarks corporais) — posição de pulsos, ombros, quadril etc.
   - **Face** (468 landmarks faciais) — inclinação e rotação da cabeça
   - **Face Blendshapes** — expressões como boca aberta (`jawOpen`)
   - **Mãos** (21 landmarks por mão) — posição dos dedos
3. A função `detectar_gesto()` avalia os landmarks em ordem de prioridade e retorna o meme correspondente
4. Um histórico dos últimos 15 frames suaviza a detecção (evita trocas rápidas)
5. O meme é redimensionado e exibido em split-screen ao lado da webcam

## Adicionando novos memes

1. Coloque a imagem na pasta `memes/`
2. Adicione a chave no dicionário `MEMES` em `main.py`
3. Crie a condição de gesto na função `detectar_gesto()`
