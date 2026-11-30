import time
from pyorbbecsdk import Context

ctx = Context()
ctx.enable_net_device_enumeration(True)

time.sleep(5)

devices = ctx.query_devices()

print("Anzahl Kameras:", devices.get_count())

for i in range(devices.get_count()):
    device = devices.get_device_by_index(i)
    info = device.get_device_info()

    print("Name:", info.get_name())
    print("Firmware:", info.get_firmware_version())