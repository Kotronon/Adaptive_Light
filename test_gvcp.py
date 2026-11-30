import socket
import struct

CAMERA_IP = "192.168.1.10"
LOCAL_IP = "192.168.1.36"
PORT = 3956

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((LOCAL_IP, 0))
sock.settimeout(3)

# GVCP Discovery Command
packet = struct.pack(
    "!BBHHH",
    0x42,
    0x01,
    0x0002,
    0x0000,
    0x0001
)

try:
    sock.sendto(packet, (CAMERA_IP, PORT))
    print("Suchanfrage gesendet")

    data, addr = sock.recvfrom(4096)

    print("Antwort erhalten von:", addr)
    print("Antwort:", data.hex())
    print("Daten:", data)

except socket.timeout:
    print("Keine Antwort von der Kamera")

finally:
    sock.close()