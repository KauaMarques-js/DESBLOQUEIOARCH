# Roadmap de Implementação

## Fase 1 — Núcleo Geométrico e Cadastro (`geometry.py` + `vision.py`)
**Meta:** abrir a webcam, desenhar os 21 pontos da mão, cadastrar uma pose livre e validar em tempo real no terminal.

- [ ] Criar ambiente virtual local para desenvolvimento (`python -m venv .venv`).
- [ ] Implementar extração dos 21 landmarks com MediaPipe Hands.
- [ ] Implementar `normalize_landmarks(landmarks)` (origem no pulso `0`, escala pela distância `0 -> 9`).
- [ ] Implementar `compute_joint_angles(landmarks)` para as juntas dos 5 dedos.
- [ ] Implementar `compare_pose(live, saved)` retornando `landmark_error`, `angle_error` e `is_match`.
- [ ] Criar subcomando `desbloqueio-arch enroll` (grava média de 10 frames em `gestos.json`).
- [ ] Criar subcomando `desbloqueio-arch test` (mostra na tela o % de match em tempo real).

**Critério de pronto:** cadastrar qualquer gesto inventado na hora e vê-lo dar `MATCH` mesmo aproximando, afastando ou movendo a mão na tela.

---

## Fase 2 — Sequência de Gestos e Anti-Falso-Positivo
**Meta:** suportar 1 ou N gestos em sequência com tempo de estabilização (`hold_time`).

- [ ] Implementar máquina de estados para sequência (`passo_1 -> passo_2 -> ...`).
- [ ] Exigir manutenção da pose por `hold_time_seconds` (padrão `0.4s`).
- [ ] Resetar a sequência automaticamente após `sequence_timeout_seconds`.
- [ ] Adicionar filtro opcional de mão (`Left`, `Right` ou `Any`).

---

## Fase 3 — Integração com o Sistema (D-Bus + `systemd --user`)
**Meta:** desbloquear de verdade a tela do Arch Linux (KDE Plasma / Hyprland).

- [ ] Implementar `monitor.py` escutando `org.freedesktop.ScreenSaver` (`ActiveChanged`) e `org.freedesktop.login1`.
- [ ] Garantir que a câmera só é aberta quando `locked == True` e liberada imediatamente ao desbloquear.
- [ ] Implementar `unlocker.py` chamando `loginctl unlock-session`.
- [ ] Adicionar `timeout_seconds` para desligar a câmera se a tela ficar bloqueada sem ninguém na frente (economiza bateria e privacidade).
- [ ] Testar o serviço `desbloqueio-arch.service` com `systemctl --user`.

---

## Fase 4 — Empacotamento e Release Open-Source
**Meta:** instalar limpo com `makepkg -si` e publicar no GitHub.

- [ ] Finalizar `pyproject.toml` e `PKGBUILD`.
- [ ] Testar instalação limpa (`makepkg -si`) e remoção (`sudo pacman -R desbloqueio-arch`).
- [ ] Adicionar licença `MIT`, `README.md` com GIF demonstrando o cadastro e o desbloqueio.
