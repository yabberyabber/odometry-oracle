#!/bin/sh
# Builds and starts the server on this computer. Open the address it prints and scan the QR code with
# the phone. Run it again if the computer's address changes, such as on another Wi-Fi.
# LINK_PORT (UDP, for the phone), VIEW_PORT, ADDRESS and PAGE can be set. The view shows the QR code and the
# pictures only to this computer, unless BIND=0.0.0.0.
set -e
cd "$(dirname "$0")"
link=${LINK_PORT:-8460}
view=${VIEW_PORT:-8461}
if [ -z "$ADDRESS" ]; then
  if [ "$(uname)" = Darwin ]; then
    ADDRESS=$(ipconfig getifaddr "$(route -n get default | awk '/interface:/ {print $2}')")
  else
    ADDRESS=$(ip -4 route get 192.0.2.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p')
  fi
fi
docker build -q -t odometry-oracle:dev server >/dev/null
docker rm -f odometry-oracle >/dev/null 2>&1 || true
docker run -d --name odometry-oracle --restart unless-stopped \
  -p "$link:$link/udp" -p "${BIND:-127.0.0.1}:$view:8080" -v odometry-oracle-data:/data \
  -e ADDRESS="$ADDRESS" -e LINK_PORT="$link" ${PAGE:+-e PAGE="$PAGE"} odometry-oracle:dev >/dev/null
echo "Open http://localhost:$view on this computer and scan the QR code. The phone will connect to $ADDRESS."
