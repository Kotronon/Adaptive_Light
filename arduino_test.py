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
        if line.startswith(("ARM_", "BASE_", "JOINTS_", "SPOT_", "ERROR", "UNKNOWN_COMMAND")):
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


def wait_for_arduino_ping(arduino, timeout=30.0):
    """Retry PING until firmware startup has completed and the loop responds."""
    deadline = time.monotonic() + timeout
    next_ping = time.monotonic()
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_ping:
            arduino.write(b"PING\n")
            arduino.flush()
            next_ping = now + 1.0
        while arduino.in_waiting:
            line = arduino.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue
            print("Arduino startup:" if line == "READY" else "Arduino:", line)
            if line == "PONG":
                return
            if line == "READY":
                next_ping = time.monotonic()
        time.sleep(0.01)
    raise TimeoutError("Arduino did not answer PING after startup")


def main():
    print("Opening:", PORT)
    print("Test modes: b=base, j=elbow+wrist, t=spot 1 tilt on D2, s=spot pan/tilt calibration")

    with open_without_reset() as arduino:
        wait_for_arduino_ping(arduino)

        mode = input("Test mode [b/j/t/s]: ").strip().lower() or "b"
        if mode not in {"b", "j", "t", "s"}:
            print("Choose b, j, t or s; no movement command sent.")
            return

        if input("Type START when the robot area is clear: ").strip() != "START":
            print("Aborted; no movement command sent.")
            return

        if mode == "b":
            print("Enter one base angle at a time, e.g. 85, 40, 130, 85. Enter q to finish.")
            print("BASE_OK confirms command acceptance, not the physical angle.")
        elif mode == "j":
            print(
                f"Enter elbow,wrist_ver in ranges {ELBOW_MIN}–{ELBOW_MAX}, "
                f"{WRIST_VER_MIN}–{WRIST_VER_MAX}; start at 50,20, then vary one angle at a time."
            )
            print("Only elbow and vertical wrist tilt will move; no physical angle feedback is available.")
        elif mode == "t":
            print("Spot 1 tilt only (D2); pan is held at 90. Enter 40–120, starting at 90.")
        else:
            print(
                "Enter spot_id,pan,tilt; spot 1 range=40–120, "
                "spot 2 range=10–170. Start with a small change."
            )
            print("Wiring: spot 1 pan=D4, tilt=D2; spot 2 pan=D7, tilt=D8.")
            print("Adjust one axis at a time and note the angles where the spot hits each table mark.")

        try:
            while True:
                prompt = (
                    f"Base angle [{BASE_MIN}–{BASE_MAX}] or q: " if mode == "b"
                    else f"Elbow,Wrist tilt [{ELBOW_MIN}–{ELBOW_MAX}, {WRIST_VER_MIN}–{WRIST_VER_MAX}] or q: " if mode == "j"
                    else "Spot 1 tilt angle [40–120] or q: " if mode == "t"
                    else "Spot id,pan,tilt [1: 40–120; 2: 10–170] or q: "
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
                elif mode == "j":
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
                elif mode == "t":
                    try:
                        angle = int(raw)
                    except ValueError:
                        print("Please enter a whole number or q.")
                        continue
                    if not 40 <= angle <= 120:
                        print("Spot tilt test is limited to 40–120 degrees.")
                        continue
                    command = f"SPOT,1,90,{angle}"
                    expected = "SPOT_OK"
                    description = f"Requested spot 1 tilt: {angle} degrees"
                else:
                    try:
                        spot_id, pan, tilt = (int(value.strip()) for value in raw.split(","))
                    except ValueError:
                        print("Enter spot_id,pan,tilt, e.g. 1,90,90.")
                        continue
                    if spot_id not in {1, 2}:
                        print("Spot ID must be 1 or 2.")
                        continue
                    angle_min, angle_max = (40, 120) if spot_id == 1 else (10, 170)
                    if (not angle_min <= pan <= angle_max
                            or not angle_min <= tilt <= angle_max):
                        print(
                            f"Spot {spot_id} pan and tilt must be "
                            f"{angle_min}–{angle_max} degrees."
                        )
                        continue
                    command = f"SPOT,{spot_id},{pan},{tilt}"
                    expected = "SPOT_OK"
                    description = f"Requested spot {spot_id}: pan={pan}°, tilt={tilt}°"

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
            if mode in {"b", "j"}:
                try:
                    send_command(arduino, "STOP", "ARM_STOPPED")
                except (RuntimeError, TimeoutError) as error:
                    print("Could not confirm STOP:", error)


def move_spot(arduino, spot_id, pan, tilt):
    command = f"SPOT,{spot_id},{pan},{tilt}\n"
    arduino.write(command.encode())
    return arduino.readline().decode().strip()

def move_spot_pan(arduino, spot_id, pan):
    command = f"SPOT,{spot_id},{pan},90"
    send_command(arduino, command, "SPOT_OK")
    return "SPOT_OK"

def move_spot_tilt(arduino, spot_id, tilt):
    command = f"SPOT,{spot_id},90,{tilt}"
    send_command(arduino, command, "SPOT_OK")
    return "SPOT_OK"


if __name__ == "__main__":
    main()
