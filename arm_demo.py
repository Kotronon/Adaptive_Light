import serial
import time
import sys
import select
import termios
import tty

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SERIAL_PORT = "/dev/cu.usbmodem21201"
BAUDRATE = 115200

# Base, Shoulder, Elbow, Wrist V, Wrist R, Gripper
NEUTRAL = (90, 90, 90, 90, 90, 40)

PAUSE = 0.4

LIMITS = [
    (0, 180),    # Base
    (15, 165),   # Shoulder
    (15, 165),   # Elbow
    (15, 165),   # Wrist vertical
    (15, 165),   # Wrist rotation
    (10, 90),    # Gripper
]

# --------------------------------------------------
# 12 demonstrations
# --------------------------------------------------

DEMOS = {
    "1": (
        "Base: left / right",
        [
            (65, 90, 90, 90, 90, 73),
            (115, 90, 90, 90, 90, 73),
            (65, 90, 90, 90, 90, 73),
        ],
    ),

    "2": (
        "Shoulder: up / down",
        [
            (90, 75, 90, 90, 90, 73),
            (90, 110, 90, 90, 90, 73),
            (90, 75, 90, 90, 90, 73),
        ],
    ),

    "3": (
        "Elbow: bend / extend",
        [
            (90, 90, 70, 90, 90, 73),
            (90, 90, 115, 90, 90, 73),
            (90, 90, 70, 90, 90, 73),
        ],
    ),

    "4": (
        "Wrist: tilt",
        [
            (90, 90, 90, 65, 90, 73),
            (90, 90, 90, 115, 90, 73),
            (90, 90, 90, 65, 90, 73),
        ],
    ),

    "5": (
        "Wrist: rotation",
        [
            (90, 90, 90, 90, 55, 73),
            (90, 90, 90, 90, 125, 73),
            (90, 90, 90, 90, 55, 73),
        ],
    ),

   "6": (
    "Gripper: open / close",
    [
        (90, 90, 90, 90, 90, 10),
        (90, 90, 90, 90, 90, 40),
        (90, 90, 90, 90, 90, 73),
        (90, 90, 90, 90, 90, 10),
    ],
),

    "7": (
        "Diagonal sweep",
        [
            (65, 80, 105, 75, 90, 73),
            (115, 105, 75, 105, 90, 73),
            (65, 80, 105, 75, 90, 73),
        ],
    ),

    "8": (
        "Wave",
        [
            (90, 105, 80, 80, 75, 73),
            (90, 105, 80, 110, 105, 73),
            (90, 105, 80, 80, 75, 73),
            (90, 105, 80, 110, 105, 73),
        ],
    ),

    "9": (
        "Scanning",
        [
            (70, 95, 95, 95, 90, 73),
            (90, 95, 95, 95, 90, 73),
            (110, 95, 95, 95, 90, 73),
            (90, 95, 95, 95, 90, 73),
        ],
    ),

    "0": (
        "Extend / retract",
        [
            (90, 80, 110, 90, 90, 73),
            (90, 110, 70, 90, 90, 73),
            (90, 80, 110, 90, 90, 73),
        ],
    ),

    "a": (
        "Zigzag",
        [
            (75, 85, 80, 75, 70, 73),
            (90, 100, 100, 100, 90, 73),
            (105, 85, 80, 75, 110, 73),
            (90, 100, 100, 100, 90, 73),
        ],
    ),

    "b": (
        "Robot dance",
        [
            (75, 110, 85, 75, 60, 73),
            (105, 80, 110, 110, 120, 73),
            (80, 100, 75, 100, 75, 73),
            (110, 85, 105, 75, 110, 73),
            (90, 90, 90, 90, 90, 73),
        ],
    ),
}

# --------------------------------------------------
# Arduino communication
# --------------------------------------------------

def send_command(arduino, command, expected, timeout=20):
    arduino.reset_input_buffer()
    arduino.write((command + "\n").encode("ascii"))
    arduino.flush()

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        line = arduino.readline()
        if not line:
            continue

        response = line.decode("ascii", errors="ignore").strip()

        if not response:
            continue

        print("Arduino:", response)

        if response == expected:
            return

        if response.startswith((
            "ARM_DISABLED",
            "ARM_BAD",
            "ARM_OUT_OF_LIMIT",
            "UNKNOWN_COMMAND",
        )):
            raise RuntimeError(response)

    raise TimeoutError(f"No response: {command}")


def move_arm(arduino, angles):
    if len(angles) != 6:
        raise ValueError("Expected 6 servo angles")

    for angle, (low, high) in zip(angles, LIMITS):
        if not low <= angle <= high:
            raise ValueError(f"Invalid servo angle: {angle}")

    command = "ARM," + ",".join(map(str, angles))

    print("Moving to:", angles)
    send_command(arduino, command, "ARM_OK")


# --------------------------------------------------
# Keyboard input without Enter
# --------------------------------------------------

def read_key(timeout=None):
    ready, _, _ = select.select(
        [sys.stdin], [], [], timeout
    )

    if ready:
        return sys.stdin.read(1).lower()

    return None


def wait_with_cancel(seconds):
    deadline = time.monotonic() + seconds

    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        key = read_key(min(0.05, remaining))

        if key in ("x", "q"):
            return key

    return None


# --------------------------------------------------
# Execute demonstrations
# --------------------------------------------------

def run_demo(arduino, key):
    name, poses = DEMOS[key]

    print(f"\n--- {name} ---")

    # Return to reference after each demonstration
    sequence = poses + [NEUTRAL]

    for index, angles in enumerate(sequence, start=1):
        interrupt = read_key(0)

        if interrupt in ("x", "q"):
            return interrupt

        print(f"Step {index}/{len(sequence)}")
        move_arm(arduino, angles)

        interrupt = wait_with_cancel(PAUSE)

        if interrupt in ("x", "q"):
            print("Demonstration interrupted")
            return interrupt

    print("Demonstration completed")
    return None


def print_menu():
    print("\n" + "=" * 44)
    print("BRACCIO ROBOT - DEMO CONTROLLER")
    print("=" * 44)

    for key, (name, _) in DEMOS.items():
        print(f" {key.upper():>2}  |  {name}")

    print("-" * 44)
    print(" H   | Arduino HOME")
    print(" R   | Neutral position")
    print(" X   | STOP (moves to neutral)")
    print(" Q   | Quit (leave current position)")
    print("=" * 44)
    print("Press a key to start a demonstration.")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    with serial.Serial(
        SERIAL_PORT,
        BAUDRATE,
        timeout=0.2
    ) as arduino:

        time.sleep(3)
        arduino.reset_input_buffer()

        send_command(arduino, "PING", "PONG")

        input("Check robot clearance. Press Enter to start: ")

        send_command(arduino, "HOME", "ARM HOME")
        move_arm(arduino, NEUTRAL)

        enabled = True

        fd = sys.stdin.fileno()
        interactive = sys.stdin.isatty()
        old_settings = None

        if interactive:
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)

        try:
            print_menu()

            while True:
                key = read_key()

                if key == "q":
                    print("\nQuitting controller")
                    break

                elif key == "h":
                    send_command(
                        arduino, "HOME", "ARM HOME"
                    )
                    enabled = True

                elif key == "r":
                    if not enabled:
                        send_command(
                            arduino, "HOME", "ARM HOME"
                        )
                        enabled = True

                    move_arm(arduino, NEUTRAL)

                elif key == "x":
                    send_command(
                        arduino, "STOP", "ARM STOPPED"
                    )
                    enabled = False
                    print("Arm disabled")

                elif key in DEMOS:
                    if not enabled:
                        send_command(
                            arduino, "HOME", "ARM HOME"
                        )
                        enabled = True

                    move_arm(arduino, NEUTRAL)

                    result = run_demo(arduino, key)

                    if result == "x":
                        send_command(
                            arduino, "STOP", "ARM STOPPED"
                        )
                        enabled = False

                    elif result == "q":
                        break

                    print("\nReady for next command.")

        finally:
            if interactive:
                termios.tcsetattr(
                    fd,
                    termios.TCSADRAIN,
                    old_settings
                )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted")
    except (serial.SerialException, TimeoutError, RuntimeError) as error:
        print("\nError:", error)
