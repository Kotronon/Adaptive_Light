from pyorbbecsdk import Context

ctx = Context()
ctx.enable_net_device_enumeration(True)

devices = ctx.query_devices()
count = devices.get_count()

print(f"Detected cameras: {count}")

# Identify cameras without opening them
for i in range(count):

    print(f"\nCamera {i + 1}")
    print("Name:", devices.get_device_name_by_index(i))
    print("Serial:", devices.get_device_serial_number_by_index(i))
    print("UID:", devices.get_device_uid_by_index(i))
    print("IP:", devices.get_device_ip_address_by_index(i))

# Open cameras without starting streams
opened_devices = []

for i in range(count):

    print(f"\nOpening camera {i + 1}")

    try:
        device = devices.get_device_by_index(i)
        opened_devices.append(device)

        print("SUCCESS")

    except Exception as e:
        print("FAILED:", e)

print(f"\nSuccessfully opened: {len(opened_devices)}/{count}")