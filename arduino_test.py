"""Interactive, base-only Braccio servo test over serial."""

import time

import serial


PORT = "/dev/cu.usbmodem21201"
BAUD_RATE = 115200
BASE_MIN = 40
BASE_MAX = 130
SETTLE_TIME_S = 2.0
ELBOW_MIN = 30
ELBOW_MAX = 120
WRIST_VER_MIN = 0
WRIST_VER_MAX = 90


def send_command(arduino, command, expected, timeout=5.0):
    arduino.write((command + "\n").encode("ascii"))
    arduino.flush()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = arduino.readline().decode("utf-8", errors="replace").strip()
        if not line:
            continue
        print("Arduino:", line)
        if line == expected:
            return
        if line.startswith(("ARM_", "BASE_", "JOINTS_", "ERROR", "UNKNOWN_COMMAND")):
            raise RuntimeError(line)

    raise TimeoutError(f"No {expected} response for {command}")


def open_without_reset():
    """Open serial with DTR/RTS low so an Uno is not reset on connect."""
    arduino = serial.Serial()
    arduino.port = PORT
    arduino.baudrate = BAUD_RATE
    arduino.timeout = 0.25
    arduino.dtr = False
    arduino.rts = False
    arduino.open()
    return arduino


def main():
    print("Opening:", PORT)
    print(f"Base-only test; permitted command range: {BASE_MIN}–{BASE_MAX} degrees")
    print("No HOME or ARM command will be sent.")

    with open_without_reset() as arduino:
        # Braccio.begin() performs an ~8 s soft start before the firmware
        # reaches its serial command loop. READY may arrive during this wait.
        time.sleep(0.5)

        mode = input("Test mode: b=base, j=elbow+wrist tilt [b]: ").strip().lower() or "b"
        if mode not in {"b", "j"}:
            print("Choose b or j; no movement command sent.")
            return

        if input("Type START when the robot area is clear: ").strip() != "START":
            print("Aborted; no movement command sent.")
            return

        if mode == "b":
            print("Enter one base angle at a time, e.g. 85, 40, 130, 85. Enter q to finish.")
            print("BASE_OK confirms command acceptance, not the physical angle.")
        else:
            print(
                f"Enter elbow,wrist_ver in ranges {ELBOW_MIN}–{ELBOW_MAX}, "
                f"{WRIST_VER_MIN}–{WRIST_VER_MAX}; start at 50,20, then vary one angle at a time."
            )
            print("Only elbow and vertical wrist tilt will move; no physical angle feedback is available.")

        try:
            while True:
                prompt = (
                    f"Base angle [{BASE_MIN}–{BASE_MAX}] or q: " if mode == "b"
                    else f"Elbow,Wrist tilt [{ELBOW_MIN}–{ELBOW_MAX}, {WRIST_VER_MIN}–{WRIST_VER_MAX}] or q: "
                )
                raw = input(prompt).strip().lower()
                if raw in {"q", "quit", "exit"}:
                    break
                if mode == "b":
                    try:
                        angle = int(raw)
                    except ValueError:
                        print("Please enter a whole number or q.")
                        continue

                    if not BASE_MIN <= angle <= BASE_MAX:
                        print(f"Angle must be between {BASE_MIN} and {BASE_MAX} degrees.")
                        continue

                    command = f"BASE,{angle}"
                    expected = "BASE_OK"
                    description = f"Requested base target: {angle} degrees"
                else:
                    try:
                        elbow_angle, wrist_angle = (int(value.strip()) for value in raw.split(","))
                    except ValueError:
                        print("Enter two whole numbers separated by a comma, e.g. 80,20.")
                        continue
                    except TypeError:
                        print("Enter elbow,wrist_ver or q.")
                        continue

                    if not ELBOW_MIN <= elbow_angle <= ELBOW_MAX:
                        print(f"Elbow must be between {ELBOW_MIN} and {ELBOW_MAX} degrees.")
                        continue
                    if not WRIST_VER_MIN <= wrist_angle <= WRIST_VER_MAX:
                        print(f"Wrist tilt must be between {WRIST_VER_MIN} and {WRIST_VER_MAX} degrees.")
                        continue

                    command = f"JOINTS,{elbow_angle},{wrist_angle}"
                    expected = "JOINTS_OK"
                    description = f"Requested elbow={elbow_angle}°, wrist tilt={wrist_angle}°"

                try:
                    send_command(arduino, command, expected, timeout=15.0)
                except (RuntimeError, TimeoutError) as error:
                    print("Command failed:", error)
                    if mode == "j":
                        print("Upload the current SpotlightController firmware for JOINTS mode.")
                    continue

                print(f"{description}; wait {SETTLE_TIME_S:.1f} s and inspect the spot/pose.")
                time.sleep(SETTLE_TIME_S)
        finally:
            try:
                send_command(arduino, "STOP", "ARM_STOPPED")
            except (RuntimeError, TimeoutError) as error:
                print("Could not confirm STOP:", error)


def move_spot(arduino, spot_id, pan, tilt):
    command = f"SPOT,{spot_id},{pan},{tilt}\n"
    arduino.write(command.encode())
    return arduino.readline().decode().strip()




if __name__ == "__main__":
    main()
    # with open_without_reset() as arduino:
    #     print(move_spot(arduino, 1, 90, 90))
    #     print(move_spot(arduino, 1, 95, 90))
    #     print(move_spot(arduino, 2, 90, 95))