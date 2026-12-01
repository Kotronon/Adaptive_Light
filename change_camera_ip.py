
from pyorbbecsdk import Context, OBDeviceIpAddrConfig

ctx = Context()
ctx.enable_net_device_enumeration(True)

devices = ctx.query_devices()

if devices.get_count() != 1:
    raise RuntimeError(
        "Connect only the camera whose IP should be changed."
    )

device = devices.get_device_by_index(0)
info = device.get_device_info()

serial = info.get_serial_number()

print("Camera:", info.get_name())
print("Serial:", serial)
print("Current IP:", info.get_device_ip_address())

if serial != "CHL8A64000KD":
    raise RuntimeError("Wrong camera connected!")

# Configure new IP address
config = OBDeviceIpAddrConfig()

config.address = "192.168.1.11"
config.netmask = info.get_device_subnet_mask()
config.gateway = info.get_device_gateway()

device.set_ip_config(config)

print("New IP configuration applied.")
print("New IP: 192.168.1.11")
