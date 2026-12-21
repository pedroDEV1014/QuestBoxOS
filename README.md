# QuestBox OS

Protótipo Android (Kotlin + C++/NDK + OpenGL ES 3.2) de um sistema VR/MR estilo "Quest" para VR Box, com:

- Renderização estéreo SBS (lado a lado) com distorção de lente (barrel) e aberração cromática
- Head tracking 3DoF (Rotation Vector / giroscópio + acelerômetro + magnetômetro) com recentralização
- Hand tracking híbrido "zero-lag" (MediaPipe Hand Landmarker GPU + One-Euro + Kalman em C++/JNI)
- Gestos: pinch (com histerese), pinch/drag (base), palm menu, fist scroll, fist hold para recentralizar
- Passthrough da câmera traseira (fundo) + modo ambiente virtual (grid)
- Dashboard espacial curvo com botões interativos e magnetic snap do raio
- Feedback háptico e áudio (click sintetizado via SoundPool)

> **Nota:** Este projeto é um protótipo arquitetural avançado. Não é um clone completo do Meta Quest 3, mas implementa a base técnica real (render SBS, distorção, 3DoF, pipeline de visão computacional, predição/filtragem nativa e UI espacial) para evoluir em dispositivo real.

## Arquitetura

```text
app/
  src/main/
    java/com/questboxos/
      MainActivity.kt                 # Ciclo de vida, fullscreen imersivo, permissões, recenter
      QuestBoxApp.kt
      audio/SpatialAudio.kt           # SoundPool + haptics
      tracking/
        HeadTracker.kt                # 3DoF sensor fusion (Rotation Vector) + recenter
        HandTrackingManager.kt        # CameraX + MediaPipe Tasks (LIVE_STREAM, GPU)
        NativeBridge.kt               # JNI bridge
        GestureBridge.kt              # Snapshot + edge detection (render thread)
        HandState.kt                  # Estado de mão (reuso, sem alocação por frame)
      ui/
        SpatialUiState.kt             # Painel/dashboard renderizado em Bitmap + hit test + magnetic snap
        VrHud.kt                      # HUD debug overlay
      vr/
        VrRenderer.kt                 # OpenGL ES 3.2 SBS, distorção, passthrough, grid, mãos, raio
      util/
        AppConfig.kt                  # Calibração/flags runtime
        PoseMath.kt
    cpp/
      CMakeLists.txt
      one_euro_filter.h               # Filtro One-Euro 1D/3D (baixa latência)
      kalman_filter.h                 # Kalman 3D constant-velocity (predição/oclusão)
      hand_tracker_native.h           # Estado do tracker + gestos
      native-lib.cpp                  # Pipeline nativo + JNI
    assets/
      hand_landmarker.task            # (OBRIGATÓRIO) modelo MediaPipe (baixar)
```

## Hand Tracking "Zero-Lag Hybrid" (4 camadas)

1. **One-Euro adaptativo por landmark (C++/JNI)**
   - `one_euro_filter.h` aplica suavização por landmark (X/Y/Z) com `minCutoff`, `beta`, `dCutoff`.
   - Reduz jitter quando a mão está parada e mantém resposta rápida em movimento.

2. **Predição por Kalman (constant velocity)**
   - `kalman_filter.h` mantém estado `[x,y,z,vx,vy,vz]` por landmark.
   - `nativePredict(nowMs)` extrapola a pose no ritmo da renderização (60–90Hz visuais), mesmo quando a inferência da IA chega mais lenta.
   - O renderer chama `NativeBridge.nativePredict()` todo frame.

3. **Dois modelos de mão (alternáveis pelo botão "Mãos" no dashboard)**
   - **Skeleton**: pontos + ossos lineares (custo mínimo).
   - **Quest**: malha de cápsulas arredondadas por osso + shader translúcido com Fresnel rim e cor/brilho que variam com o pinch (visual próximo ao Meta Quest). Geometria e índices pré-alocados: zero alocação por frame.

4. **Gestos com histerese + interação direta/magnética**
   - Pinch com limiar de início/fim (`pinchStart`/`pinchEnd`) para evitar flicker.
   - Detecção de punho fechado (fist), scroll por movimento vertical com punho fechado, palm menu (palma aberta voltada à câmera), e hold de 2s para recentralizar.
   - `SpatialUiState.magneticSnap()` aplica snapping magnético suave nos botões.

5. **Fallback de oclusão/borda (edge-aware)**
   - O estado nativo mantém `lastSeenMs` e `ageMs`.
   - Se a mão some, ela permanece visível por até `occlusionGraceMs` (default 300ms) com predição por inércia e fade-out no renderer.

## Renderização (OpenGL ES 3.2 SBS)

- Viewport dividido em 2 (olho esquerdo/direito)
- Projeção perspectiva por olho com offset de IPD
- Head pose 3DoF aplicada na view matrix
- Shader de passthrough com distorção barrel (`k1`, `k2`) e aberração cromática
- Painel espacial em textura (bitmap) + mãos (pontos/linhas) + raio de interação
- Modo virtual: grid escuro futurista

## Requisitos

- Android Studio (Koala+ recomendado) / Android SDK 34
- JDK 17
- Android NDK + CMake (SDK Manager)
- Dispositivo Android físico (recomendado) com:
  - câmera traseira
  - giroscópio/acelerômetro
  - Android 8.0+ (minSdk 26)

## Setup obrigatório (modelo de mão)

Baixe o modelo do MediaPipe Hand Landmarker e coloque em:

`app/src/main/assets/hand_landmarker.task`

Download oficial (float16):

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Sem esse arquivo, o app abre, mas o hand tracking não inicializa (o restante do VR/3DoF/painel continua funcionando).

## Build (APK debug)

### Windows (PowerShell)
```powershell
cd "C:\Users\pedro\Documents\Projeto Padrão\QuestBoxOS"
.\gradlew.bat assembleDebug
```

### Linux/macOS
```bash
cd QuestBoxOS
./gradlew assembleDebug
```

Saída do APK:

`app/build/outputs/apk/debug/app-debug.apk`

## Instalação no celular

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Controles / Uso (VR Box)

- **Rencentralizar**: botões de volume (+/-) ou gesto de punho fechado segurado por ~2s
- **Pinch (polegar + indicador)**: clique no painel
- **Palm menu**: mostrar a palma voltada para a câmera (abre/fecha menu rápido)
- **Fist scroll**: fechar a mão e mover verticalmente para rolar conteúdo
- **Botões do painel**: Recenter / Passthrough / Calibrar

## Calibração (no código/config)

Ajustes rápidos em `app/src/main/java/com/questboxos/util/AppConfig.kt`:

- `ipdMeters` (distância interpupilar)
- `lensDistortionK1`, `lensDistortionK2` (distorção da lente do VR Box)
- `chromaticAberration`
- `eyeFovDegrees`
- `passthroughStereoOffset`
- limiares de gesto/pinch

## Performance (práticas aplicadas)

- Câmera + MediaPipe em executor dedicado (thread separada da renderização GL)
- Predição nativa por frame (Kalman) para suavizar latência de inferência
- Buffers reutilizados no renderer (sem alocações no loop de desenho para mãos/raio/painel/grid)
- `STRATEGY_KEEP_ONLY_LATEST` no CameraX
- Modo imersivo + `FLAG_KEEP_SCREEN_ON` + brilho alto fixo

## Limitações do protótipo (próximos passos)

- **WebView em textura 3D**: o painel atual é um dashboard bitmap (base para integração). Para browser real, usar `SurfaceTexture`/`ImageReader` + upload GL.
- **Passthrough estéreo real**: aqui é mono com offset simulado (VR Box comum tem 1 câmera). Estéreo real exige hardware compatível.
- **Posicionamento 6DoF**: implementado 3DoF (orientação). 6DoF exigiria SLAM/ARCore/visual-inertial odometry.
- **Oclusão avançada de mãos**: fallback por inércia + fade está implementado; o próximo passo é depth/segmentation.
- **Calibração UI completa**: valores expostos em `AppConfig` (rápido para tuning); pode virar menu de calibração persistente.

## Troubleshooting

- **Erro de CMake/NDK**: instale "NDK (Side by side)" e "CMake" no Android Studio SDK Manager.
- **Hand tracking não inicia**: confirme `app/src/main/assets/hand_landmarker.task`.
- **Câmera preta/sem permissão**: conceda permissão de câmera; teste em dispositivo físico.
- **FPS baixo**: reduza resolução de análise no `HandTrackingManager` (já 640x480), desative passthrough, ou use CPU/GPU delegate conforme aparelho.
