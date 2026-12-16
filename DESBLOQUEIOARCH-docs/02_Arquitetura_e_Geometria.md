# Arquitetura Técnica e Reconhecimento Geométrico

## 1. Visão Geral do Fluxo

```text
[Tela Bloqueada] ──(D-Bus: Lock / ActiveChanged)──> [Daemon acorda]
                                                          │
                                                          ▼
                                                 [Abre /dev/video0]
                                                          │
                                                          ▼
                                       [MediaPipe extrai 21 pontos (x,y,z)]
                                                          │
                                                          ▼
                                     [Normalização + Ângulos das Juntas]
                                                          │
                                                          ▼
                                  [Compara com ~/.config/.../gestos.json]
                                       │                           │
                                  (Não bateu)                   (Bateu!)
                                       │                           │
                                       ▼                           ▼
                              [Continua lendo /           [loginctl unlock-session]
                               Timeout de câmera]                  │
                                                                   ▼
                                                      [Fecha câmera e dorme]
```

---

## 2. Como Funciona o Reconhecimento Sem Gestos Pré-Fixados

O **MediaPipe Hands** detecta 21 pontos anatômicos (`landmarks` 0 a 20) em tempo real:
- `0`: Pulso (Wrist)
- `1–4`: Polegar (CMC, MCP, IP, TIP)
- `5–8`: Indicador (MCP, PIP, DIP, TIP)
- `9–12`: Médio (MCP, PIP, DIP, TIP)
- `13–16`: Anelar (MCP, PIP, DIP, TIP)
- `17–20`: Mínimo (MCP, PIP, DIP, TIP)

Para que o sistema reconheça **qualquer pose programada pelo usuário** sem depender de onde a mão está na tela ou da distância até a webcam, aplicamos 3 etapas matemáticas simples:

### Etapa 1 — Invariância de Posição (Translação)
Subtraímos a coordenada do pulso (`L[0]`) de todos os 21 pontos. Agora o pulso é sempre a origem `(0, 0, 0)`:

```text
P[i] = L[i] - L[0]   para i = 0..20
```

### Etapa 2 — Invariância de Distância (Escala)
Calculamos o tamanho da palma usando a distância euclidiana entre o pulso (`L[0]`) e a base do dedo médio (`L[9]`):

```text
escala = || L[9] - L[0] ||
P_norm[i] = P[i] / escala
```

Com isso, a mão perto da câmera ou longe da câmera gera exatamente os mesmos valores normalizados.

### Etapa 3 — Assinatura de Ângulos das Juntas (Finger Joint Angles)
Além dos 21 pontos normalizados, calculamos o ângulo interno de cada junta dos 5 dedos usando produto escalar entre vetores adjacentes (ex: `MCP -> PIP` e `PIP -> DIP`):

```text
cos(theta) = (v1 · v2) / (||v1|| * ||v2||)
```

Os ângulos das juntas capturam com precisão o quanto cada dedo está dobrado ou esticado e são naturalmente invariantes a posição, escala e rotação da mão.

---

## 3. Critério de Match (Validação)

Ao comparar o frame atual com a pose salva em `gestos.json`, o comparador calcula duas métricas:
1. **Erro Médio dos Pontos Normalizados (`landmark_error`):** distância euclidiana média entre `P_norm` atual e o `P_norm` salvo.
2. **Erro Médio dos Ângulos (`angle_error`):** diferença média em graus nas juntas dos dedos.

A pose é considerada **válida** quando ambos ficam abaixo dos limiares configurados no `config.toml` (ex: `landmark_error <= 0.14` e `angle_error <= 18°`) de forma contínua durante `hold_time` (ex: `0.4s`), eliminando falsos positivos de movimentos aleatórios.

---

## 4. Integração Segura com o Arch Linux

| Componente | Mecanismo | Detalhes |
| :--- | :--- | :--- |
| **Detectar bloqueio (KDE Plasma)** | D-Bus (`org.freedesktop.ScreenSaver`) | Escuta o sinal `ActiveChanged(bool)`. |
| **Detectar bloqueio (Hyprland / genérico)** | D-Bus (`org.freedesktop.login1`) | Escuta `Lock` / `Unlock` na sessão do `logind` ou verifica processo `hyprlock`. |
| **Desbloquear sessão** | `loginctl unlock-session $XDG_SESSION_ID` | Comando oficial do `systemd-logind`; fecha o lockscreen do KDE/Hyprland sem precisar de `root`. |
| **Execução em 2º plano** | `systemd --user` | Sobe junto com a sessão gráfica e fica em repouso total quando desbloqueado. |
