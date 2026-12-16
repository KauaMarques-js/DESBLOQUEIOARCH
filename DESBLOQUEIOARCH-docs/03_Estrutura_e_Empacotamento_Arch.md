# Estrutura do Projeto, Configuração e Empacotamento (Arch Linux)

## 1. Estrutura de Diretórios

```text
DESBLOQUEIOARCH/
├── docs/
│   ├── 01_PRD_e_Escopo.md
│   ├── 02_Arquitetura_e_Geometria.md
│   ├── 03_Estrutura_e_Empacotamento_Arch.md
│   └── 04_Roadmap_e_Implementacao.md
├── src/
│   └── desbloqueio_arch/
│       ├── __init__.py
│       ├── cli.py          # Comandos: enroll, test, daemon
│       ├── geometry.py     # Normalização dos 21 pontos + ângulos das juntas + comparador
│       ├── vision.py       # Captura OpenCV + MediaPipe Hands
│       ├── storage.py      # Leitura/escrita de gestos.json e config.toml
│       ├── monitor.py      # Escuta D-Bus (KDE/logind) para ligar/desligar a câmera
│       └── unlocker.py     # Executa loginctl unlock-session
├── systemd/
│   └── desbloqueio-arch.service
├── config.example.toml
├── pyproject.toml
├── PKGBUILD
└── README.md
```

---

## 2. Formato dos Arquivos de Configuração

### `~/.config/desbloqueio-arch/config.toml`
```toml
[camera]
device_index = 0
fps = 15
timeout_seconds = 30          # Desliga a câmera se ninguém aparecer em 30s

[matching]
max_landmark_error = 0.14     # Tolerância dos 21 pontos normalizados (menor = mais rígido)
max_angle_error_deg = 18.0    # Tolerância média dos ângulos das juntas em graus
hold_time_seconds = 0.4       # Tempo que precisa manter a pose estável
sequence_timeout_seconds = 5.0

[system]
unlock_command = "loginctl unlock-session"
```

### `~/.config/desbloqueio-arch/gestos.json` (Gerado pelo `enroll`)
```json
{
  "version": 1,
  "sequence": [
    {
      "name": "passo_1",
      "handedness": "Right",
      "landmarks_norm": [
        [0.0, 0.0, 0.0]
      ],
      "joint_angles_deg": [165.2, 172.0, 42.5]
    }
  ]
}
```
*(Armazena apenas o vetor médio normalizado dos 21 pontos e os ângulos das juntas — nenhuma imagem da mão é gravada.)*

---

## 3. Serviço `systemd --user`

Arquivo: `systemd/desbloqueio-arch.service` (instalado em `/usr/lib/systemd/user/`):

```ini
[Unit]
Description=DESBLOQUEIOARCH - Desbloqueio por gestos da mão
After=graphical-session.target

[Service]
Type=simple
ExecStart=/usr/bin/desbloqueio-arch daemon
Restart=on-failure
RestartSec=3

[Install]
WantedBy=graphical-session.target
```

Ativação pelo usuário:
```bash
systemctl --user enable --now desbloqueio-arch.service
```

---

## 4. `PKGBUILD` Base para Arch Linux

```bash
pkgname=desbloqueio-arch
pkgver=0.1.0
pkgrel=1
pkgdesc="Desbloqueio de sessão no Arch Linux via geometria customizada de gestos da mão"
arch=('any')
url="https://github.com/KauaMarques-js/DESBLOQUEIOARCH"
license=('MIT')
depends=(
  'python'
  'python-opencv'
  'python-numpy'
  'python-dbus-next'
)
makedepends=('python-build' 'python-installer' 'python-wheel' 'python-setuptools')
source=("$pkgname-$pkgver.tar.gz")
sha256sums=('SKIP')

build() {
  cd "$srcdir/$pkgname-$pkgver"
  python -m build --wheel --no-isolation
}

package() {
  cd "$srcdir/$pkgname-$pkgver"
  python -m installer --destdir="$pkgdir" dist/*.whl
  install -Dm644 systemd/desbloqueio-arch.service     "$pkgdir/usr/lib/systemd/user/desbloqueio-arch.service"
  install -Dm644 config.example.toml     "$pkgdir/usr/share/$pkgname/config.example.toml"
}
```

> **Nota sobre o MediaPipe no Arch:** como o `mediapipe` costuma exigir Python específico ou roda melhor isolado via wheel/venv caso o Python do sistema esteja na versão mais recente, vale testar na Fase 1 se o pacote `python-mediapipe` do AUR ou um `venv` interno gerenciado pelo pacote é a opção mais estável na sua máquina.
