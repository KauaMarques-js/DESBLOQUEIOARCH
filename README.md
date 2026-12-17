# DESBLOQUEIOARCH

Utilitário leve, open-source e nativo para **Arch Linux** que desbloqueia a sessão gráfica (KDE Plasma 6 Wayland, Hyprland, Sway) usando **gestos padronizados da mão** (em 1 passo ou sequência de quantos passos você quiser) capturados pela webcam.

- **12 gestos padronizados reconhecidos na hora (qualquer mão, distância ou posição):**
  `joia`, `deslike`, `ok`, `paz`, `mao_aberta`, `punho`, `apontar`, `tres`, `quatro`, `rock`, `eu_te_amo`, `shaka`.
- **100% local e offline:** nenhuma imagem sai da RAM; apenas a sequência de gestos escolhida é gravada em `~/.config/desbloqueio-arch/gestos.json`.
- **Overlay nativo na tela de bloqueio do KDE Plasma 6:** mostra o preview da câmera em `/dev/shm` com o esqueleto dos 21 pontos, o gesto esperado, os passos concluídos e a contagem regressiva de fechamento.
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

1. **Veja os gestos disponíveis e cadastre sua sequência (1, 2, 3 ou mais passos):**
   ```bash
   desbloqueio-arch gestos

   # Opção A — direto pelo terminal (instantâneo):
   desbloqueio-arch enroll --gestos joia ok paz

   # Opção B — visualmente pela webcam:
   desbloqueio-arch enroll
   ```
   *(Na webcam: `ESPAÇO` adiciona o gesto detectado, `BACKSPACE` desfaz o último, `ENTER` salva, `R` limpa.)*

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
