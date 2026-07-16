"""UDP fan-out: слушает поток прибора на 6321 и рассылает копии на локальные порты.

Зачем: на одном порту слушает только ОДИН процесс. Чтобы одновременно работали и
робот (unity_stream), и плеер каналов — этот скрипт принимает на 6321 и дублирует
на 6322 и 6323.

Запуск (3 терминала на Mac):
    python scripts/udp_fanout.py                          # 6321 -> 6322, 6323
    python -m utils.unity_stream --udp 6322               # робот берёт копию с 6322
    python scripts/emg_player.py --udp 6323               # плеер берёт копию с 6323
"""
import socket
import sys

IN_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 6321
OUT_PORTS = [int(p) for p in sys.argv[2:]] or [6322, 6323]

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", IN_PORT))
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"fan-out: слушаю {IN_PORT} -> раздаю на {OUT_PORTS} (Ctrl+C выход)")

n = 0
while True:
    data, _ = s.recvfrom(65535)
    n += 1
    for p in OUT_PORTS:
        tx.sendto(data, ("127.0.0.1", p))
    if n % 200 == 0:
        print(f"  ... {n} пакетов роздано")
