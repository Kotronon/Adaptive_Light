"""
Send measured-world targets to the Braccio through inverse-kinematic lookup.
"""

import serial
import time

from inverse_arm_kinematics import solve_inverse


SERIAL_PORT = "/dev/cu.usbmodem21201"
BAUD_RATE = 115200
MAX_ALLOWED_ERROR_M = 0.020


def send_arm_target(arduino, target_world):
    angles, status = solve_inverse(target_world, step=5)

    if angles is None:
        raise RuntimeError(status["reason"])

    error_m = status["error_m"]
    if error_m > MAX_ALLOWED_ERROR_M:
        raise RuntimeError(
            f"Predicted position error too large: {error_m * 1000:.1f} mm"
        )

    command = "ARM," + ",".join(str(value) for value in angles)
    arduino.write((command + "\n").encode("ascii"))
    arduino.flush()

    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        line = arduino.readline()
        if not line:
            continue

        response = line.decode("utf-8", errors="replace").strip()
        if response:
            print("Arduino:", response)

        if response == "ARM_OK":
            return angles, status

        if response.startswith(("ARM_", "UNKNOWN_COMMAND")):
            raise RuntimeError(response)

    raise TimeoutError("No ARM_OK response")


def main():
    print("Inverse arm control test")
    target_world = input(
        "Target X,Y,Z in meters (board frame): "
    ).strip()

    try:
        target = [float(value.strip()) for value in target_world.split(",")]
    except ValueError:
        raise RuntimeError("Invalid target")

    if len(target) != 3:
        raise RuntimeError("Expected exactly X,Y,Z")

    with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.5) as arduino:
        time.sleep(3)
        arduino.reset_input_buffer()

        arduino.write(b"PING\n")
        arduino.flush()
        time.sleep(0.5)

        arduino.write(b"HOME\n")
        arduino.flush()
        time.sleep(2)

        angles, status = send_arm_target(arduino, target)
        print("Servo angles:", angles)
        print("Status:", status)


if __name__ == "__main__":
    main()
