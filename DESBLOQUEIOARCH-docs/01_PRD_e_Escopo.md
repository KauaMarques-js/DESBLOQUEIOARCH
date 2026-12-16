# DESBLOQUEIOARCH — PRD e Escopo

## 1. Objetivo
Criar um utilitário leve, open-source e nativo para **Arch Linux** que permite desbloquear a sessão do notebook usando **qualquer gesto ou sequência de gestos livres com a mão**, capturados pela webcam.

Diferente de soluções engessadas com gestos pré-definidos (`joinha`, `paz e amor`, `mão aberta`), o sistema **não possui gestos fixos no código**. Ele lê os **21 pontos anatômicos (landmarks)** das juntas e dedos da mão, aprende exatamente a pose que o usuário cadastrar e desbloqueia a sessão quando a geometria ao vivo bater com o padrão programado.

---

## 2. Princípios de Design
- **Zero gestos pré-fixados:** o usuário inventa qualquer pose (um sinal específico de dedos, um selo, uma sequência de 2 ou 3 poses).
- **100% local e offline:** nenhuma imagem sai da RAM, nada é salvo em disco além das coordenadas matemáticas do gesto cadastrado.
- **Baixo consumo (Câmera sob demanda):** o serviço dorme em 0% de CPU enquanto a tela está desbloqueada. A webcam só liga quando a tela trava e desliga no instante do desbloqueio.
- **Seguro para o Arch (sem mexer no PAM):** utiliza eventos oficiais do `systemd-logind` / D-Bus (`loginctl unlock-session`). A senha tradicional do sistema continua funcionando como fallback em ambientes escuros ou sem câmera.
- **Código aberto e legível:** arquitetura modular em Python, fácil de auditar, modificar e empacotar via `PKGBUILD`.

---

## 3. Fluxo do Usuário

### A. Cadastro da Senha de Gesto (`enroll`)
1. O usuário roda `desbloqueio-arch enroll` no terminal.
2. O programa abre a webcam desenhando o esqueleto dos 21 pontos da mão em tempo real.
3. O usuário faz a pose desejada e pressiona `Espaço` (captura 5–10 frames rápidos para tirar a média e reduzir ruído).
4. Opcionalmente, cadastra uma segunda ou terceira pose para formar uma sequência.
5. O perfil geométrico é salvo em `~/.config/desbloqueio-arch/gestos.json`.

### B. Uso no Dia a Dia (Daemon em 2º plano)
1. O usuário bloqueia a tela (KDE Plasma, Hyprland, Sway, etc.).
2. O daemon escuta o sinal de bloqueio via D-Bus e ativa a webcam.
3. O usuário faz o gesto (ou sequência) na frente da câmera.
4. Quando os pontos das juntas e dedos batem com a tolerância configurada por `hold_time` segundos (ex: `0.4s`), o daemon executa o desbloqueio da sessão e desliga a câmera imediatamente.

---

## 4. Requisitos Não-Funcionais
- **SO Alvo:** Arch Linux (Wayland — KDE Plasma 6 e Hyprland).
- **Latência de desbloqueio:** < 1,5s após estabilizar o gesto.
- **Tolerância à distância/posição:** deve reconhecer o gesto independente de a mão estar mais perto, mais longe ou deslocada no quadro da câmera.
- **Privacidade:** LED da câmera desligado fora da tela de bloqueio; encerramento limpo do dispositivo `/dev/video0`.
