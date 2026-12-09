#!/usr/bin/env bash
# One-time (and re-runnable) setup of the Ubuntu 24.04 server. Idempotent.
#   sudo bash scripts/server_setup.sh
# - Docker Engine + compose plugin (Docker's apt repository); your user joins the docker group
# - 2 GB swap file (/swapfile), kept across reboots
# - unattended security upgrades
# - timezone Asia/Kolkata, and the nightly cron entry (01:30 IST) + log rotation
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "run with sudo: sudo bash $0" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_USER="${SUDO_USER:-ubuntu}"
SWAP_FILE=/swapfile
SWAP_SIZE=2G
CRON_FILE=/etc/cron.d/whymatch
LOGROTATE_FILE=/etc/logrotate.d/whymatch
export DEBIAN_FRONTEND=noninteractive

say() { echo "==> $*"; }

# --- Docker Engine + compose plugin ---
if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  say "Docker and the compose plugin are already installed"
else
  say "installing Docker from Docker's apt repository"
  apt-get update -y
  apt-get install -y ca-certificates curl
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  # shellcheck disable=SC1091
  codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $codename stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker
if id -nG "$APP_USER" | tr ' ' '\n' | grep -qx docker; then
  say "$APP_USER is already in the docker group"
else
  usermod -aG docker "$APP_USER"
  say "added $APP_USER to the docker group (log out and back in for it to apply)"
fi

# --- Swap ---
if swapon --show=NAME --noheadings | grep -qx "$SWAP_FILE"; then
  say "swap $SWAP_FILE is already on"
else
  if [[ ! -f $SWAP_FILE ]]; then
    say "creating $SWAP_SIZE swap file"
    fallocate -l "$SWAP_SIZE" "$SWAP_FILE" || dd if=/dev/zero of="$SWAP_FILE" bs=1M count=2048
    chmod 600 "$SWAP_FILE"
    mkswap "$SWAP_FILE"
  fi
  swapon "$SWAP_FILE"
fi
grep -q "^$SWAP_FILE " /etc/fstab || echo "$SWAP_FILE none swap sw 0 0" >> /etc/fstab
# Prefer RAM; swap only absorbs peaks (nightly embed next to the running worker).
echo "vm.swappiness=10" > /etc/sysctl.d/99-whymatch-swap.conf
sysctl -q -p /etc/sysctl.d/99-whymatch-swap.conf

# --- Unattended security upgrades ---
apt-get install -y unattended-upgrades cron logrotate
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'EOF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
EOF
systemctl enable --now unattended-upgrades
say "unattended security upgrades enabled"

# --- Timezone (cron times below are IST) ---
timedatectl set-timezone Asia/Kolkata
say "timezone: $(timedatectl show -p Timezone --value)"

# --- Nightly cron entry: 01:30 IST ---
mkdir -p "$REPO_DIR/logs"
chown "$APP_USER": "$REPO_DIR/logs"
cat > "$CRON_FILE" <<EOF
# WhyMatch nightly: ingest -> embed -> queue morning matches (written by scripts/server_setup.sh)
SHELL=/bin/bash
30 1 * * * $APP_USER /bin/bash $REPO_DIR/scripts/cron_nightly.sh
EOF
chmod 644 "$CRON_FILE"
systemctl enable cron
systemctl restart cron  # cron reads the timezone only when it starts
say "cron entry installed: $CRON_FILE (01:30 IST, log $REPO_DIR/logs/nightly.log)"

cat > "$LOGROTATE_FILE" <<EOF
$REPO_DIR/logs/*.log {
    weekly
    rotate 8
    compress
    missingok
    notifempty
    copytruncate
}
EOF
say "log rotation: $LOGROTATE_FILE"

say "done. Next: log out and back in (docker group), then:"
echo "    cd $REPO_DIR && docker compose -f docker-compose.prod.yml up -d --build"
