import socket

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(('0.0.0.0', 6321))
print("слушаю 6321...")

while True:
    data, addr = s.recvfrom(65535)
    print(f"{len(data)} байт от {addr[0]}: {data[:32].hex(' ')}")