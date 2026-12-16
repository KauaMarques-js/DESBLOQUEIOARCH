# DESBLOQUEIOARCH

Utilitário leve, open-source e nativo para **Arch Linux** que desbloqueia a sessão gráfica (KDE Plasma 6 Wayland, Hyprland, Sway) usando **qualquer gesto ou sequência de gestos livres com a mão** capturados pela webcam.

- **Zero gestos pré-fixados:** extrai os 21 landmarks anatômicos da mão (MediaPipe Hands), normaliza translação/escala e calcula os 15 ângulos internos das juntas dos dedos.
- **100% local e offline:** nenhuma imagem sai da RAM; apenas coordenadas matemáticas normalizadas são gravadas em `~/.config/desbloqueio-arch/gestos.json`.
- **Câmera sob demanda (0% CPU ocioso):** o daemon `systemd --user` dorme até receber o evento D-Bus de bloqueio (`org.freedesktop.ScreenSaver` no KDE Plasma / `org.freedesktop.login1` no Hyprland/Sway) e fecha `/dev/video0` imediatamente ao desbloquear ou após timeout.
- **Seguro (sem alterar PAM):** desbloqueia via `loginctl unlock-session`. Sua senha normal continua funcionando sempre como fallback.

## Instalação no Arch Linux (via `PKGBUILD`)

Certifique-se de ter `base-devel` instalado e rode:

```bash
cd packaging/arch
makepkg -si
```

Isso instala as dependências oficiais do Arch (`python-opencv`, `python-numpy`, `python-dbus-next`, `systemd`), o modelo offline `hand_landmarker.task`, o comando `/usr/bin/desbloqueio-arch` e o serviço `/usr/lib/systemd/user/desbloqueio-arch.service`.

## Como usar

1. **Cadastre seu gesto (ou sequência de 2–3 poses):**
   ```bash
   desbloqueio-arch enroll
   ```
   - `ESPAÇO`: captura 10 frames e calcula a média da pose atual.
   - `ENTER`: salva em `~/.config/desbloqueio-arch/gestos.json`.
   - `R`: limpa e recomeça | `H`: alterna filtro de mão | `Q`/`ESC`: cancela.

2. **Teste em tempo real:**
   ```bash
   desbloqueio-arch test
   ```

3. **Ative o overlay da câmera na tela de bloqueio do KDE Plasma 6 (opcional):**
   ```bash
   desbloqueio-arch lockscreen-overlay
   ```
   *(Para remover depois: `desbloqueio-arch lockscreen-overlay --uninstall`.)*

4. **Ative para iniciar automaticamente com o bloqueio de tela do sistema:**
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now desbloqueio-arch.service
   ```

5. **Verifique o status e os logs:**
   ```bash
   desbloqueio-arch status
   journalctl --user -u desbloqueio-arch.service -f
   ```

## Configuração

Edite `~/.config/desbloqueio-arch/config.toml` (criado automaticamente no `enroll` ou via `desbloqueio-arch init-config`):

- `camera.device_index`: índice da webcam (`/dev/video0` = `0`).
- `camera.timeout_seconds`: tempo máximo de câmera ligada na tela de bloqueio (padrão `30`s).
- `matching.max_landmark_error`: tolerância dos 21 pontos normalizados (padrão `0.14`).
- `matching.max_angle_error_deg`: tolerância média dos ângulos em graus (padrão `18.0`).
- `matching.hold_time_seconds`: tempo mantendo a pose para evitar falsos positivos (padrão `0.4`s).
- `matching.check_handedness`: `true` exige a mesma mão (`Left`/`Right`) cadastrada.

## Remoção limpa

```bash
systemctl --user disable --now desbloqueio-arch.service
sudo pacman -Rns desbloqueio-arch
```
