"""Диагностика UDP-приёма: просто слушаем порт и печатаем, что приходит.

Запуск на Mac:   python scripts/udp_check.py           (порт 6321)
                 python scripts/udp_check.py 6321
Если после запуска отправителя на Windows тут ничего не печатается —
проблема в сети/файрволе/IP, а не в распознавании.
"""
import socket
import sys
import time

port = int(sys.argv[1]) if len(sys.argv) > 1 else 6321
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", port))
print(f"слушаю 0.0.0.0:{port} ... (Ctrl+C для выхода)")
print("жду пакеты — запусти отправитель на Windows\n")

n = 0
total = 0
t0 = time.time()
while True:
    data, addr = s.recvfrom(65535)
    n += 1
    total += len(data)
    if n <= 5 or n % 50 == 0:            # печатаем первые 5 и далее каждый 50-й
        text = data.decode("utf-8", errors="ignore")
        # первая «похожая на данные» строка
        line = next((ln for ln in text.replace("\r", "\n").split("\n") if ";" in ln), "")
        print(f"#{n:5d}  {len(data):5d} б от {addr[0]}  |  {line[:80]}")
    if n % 20 == 0:
        dt = time.time() - t0
        print(f"    ... всего {n} пакетов, {total} байт, ~{total/max(dt,1e-6)/1024:.0f} КБ/с")
