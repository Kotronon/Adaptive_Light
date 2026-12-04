#include <Arduino.h>
#include <Braccio.h>
#include <Servo.h>

Servo base;
Servo shoulder;
Servo elbow;
Servo wrist_rot;
Servo wrist_ver;
Servo gripper;

extern int step_base;
extern int step_shoulder;
extern int step_elbow;
extern int step_wrist_rot;
extern int step_wrist_ver;
extern int step_gripper;

const int HOME_BASE = 90;
const int HOME_SHOULDER = 90;
const int HOME_ELBOW = 75;
const int HOME_WRIST_VER = 0;
const int HOME_WRIST_ROT = 90;
const int HOME_GRIPPER = 73;
const unsigned long SERVO_STEP_INTERVAL_MS = 20;
const int SPOT1_MIN_ANGLE = 40;
const int SPOT1_MAX_ANGLE = 120;
const int SPOT2_MIN_ANGLE = 10;
const int SPOT2_MAX_ANGLE = 170;

bool armEnabled = false;
bool baseOnlyMode = false;
bool elbowWristOnlyMode = false;
unsigned long lastServoStep = 0;
int targetBase = HOME_BASE;
int targetShoulder = HOME_SHOULDER;
int targetElbow = HOME_ELBOW;
int targetWristVer = HOME_WRIST_VER;
int targetWristRot = HOME_WRIST_ROT;
int targetGripper = HOME_GRIPPER;


Servo spot1Pan;
Servo spot1Tilt;
Servo spot2Pan;
Servo spot2Tilt;

void setupSpots() {
    // Arduino Uno AVR uses numeric pin IDs; D2/D4/etc. aliases are undefined.
    // On this wiring D2 is the tilt servo and D4 is pan for spot 1.
    // Spot 2 wiring: D7 is pan and D8 is tilt.
    spot1Tilt.attach(2);
    spot1Pan.attach(4);
    spot2Pan.attach(7);
    spot2Tilt.attach(8);

    spot1Pan.write(90);
    spot1Tilt.write(90);
    spot2Pan.write(90);
    spot2Tilt.write(90);
}

bool handleSpotCommand(const String &cmd) {
    if (!cmd.startsWith("SPOT,")) return false;

    int id, pan, tilt;

    if (sscanf(cmd.c_str(), "SPOT,%d,%d,%d",
               &id, &pan, &tilt) != 3) {
        Serial.println("SPOT_ERROR");
        return true;
    }
    

    if (id < 1 || id > 2) {
        Serial.println("SPOT_LIMIT");
        return true;
    }

    const int minAngle = id == 1 ? SPOT1_MIN_ANGLE : SPOT2_MIN_ANGLE;
    const int maxAngle = id == 1 ? SPOT1_MAX_ANGLE : SPOT2_MAX_ANGLE;
    if (pan < minAngle || pan > maxAngle ||
        tilt < minAngle || tilt > maxAngle) {
        Serial.println("SPOT_LIMIT");
        return true;
    }

    if (id == 1) {
        spot1Pan.write(pan);
        spot1Tilt.write(tilt);
    } else {
        spot2Pan.write(pan);
        spot2Tilt.write(tilt);
    }

    Serial.println("SPOT_OK");
    return true;
}

void stepServo(Servo &servo, int &position, int target) {
    if (position == target) {
        return;
    }

    position += position < target ? 1 : -1;
    servo.write(position);
}

void serviceArmMotion() {
    if (!armEnabled) {
        return;
    }

    unsigned long now = millis();
    if (now - lastServoStep < SERVO_STEP_INTERVAL_MS) {
        return;
    }
    lastServoStep = now;

    if (elbowWristOnlyMode) {
        stepServo(elbow, step_elbow, targetElbow);
        stepServo(wrist_ver, step_wrist_ver, targetWristVer);
        return;
    }

    stepServo(base, step_base, targetBase);
    if (baseOnlyMode) {
        return;
    }
    stepServo(shoulder, step_shoulder, targetShoulder);
    stepServo(elbow, step_elbow, targetElbow);
    stepServo(wrist_ver, step_wrist_ver, targetWristVer);
    stepServo(wrist_rot, step_wrist_rot, targetWristRot);
    stepServo(gripper, step_gripper, targetGripper);
}

void holdCurrentPosition(bool disableArm) {
    targetBase = step_base;
    targetShoulder = step_shoulder;
    targetElbow = step_elbow;
    targetWristVer = step_wrist_ver;
    targetWristRot = step_wrist_rot;
    targetGripper = step_gripper;
    if (disableArm) {
        armEnabled = false;
    }
}

void setup() {
    Serial.begin(115200);

    Braccio.begin();
    setupSpots();
    armEnabled = false;
    targetBase = step_base;
    targetShoulder = step_shoulder;
    targetElbow = step_elbow;
    targetWristVer = step_wrist_ver;
    targetWristRot = step_wrist_rot;
    targetGripper = step_gripper;

    Serial.println("READY");
}

void loop() {
    serviceArmMotion();

    if (!Serial.available()) {
        return;
    }

    String command = Serial.readStringUntil('\n');
    command.trim();

    if (handleSpotCommand(command)) {
        return;
    }

    if (command == "PING") {
        Serial.println("PONG");
        return;
    }

    if (command == "BASE_STATUS") {
        Serial.print("BASE_STATE,");
        Serial.print(step_base);
        Serial.print(",");
        Serial.println(targetBase);
        return;
    }

    if (command.startsWith("JOINTS,")) {
        int elbowAngle, wristVerAngle;
        if (sscanf(command.c_str(), "JOINTS,%d,%d", &elbowAngle, &wristVerAngle) != 2) {
            Serial.println("JOINTS_BAD_FORMAT");
            return;
        }
        if (elbowAngle < 30 || elbowAngle > 120 ||
            wristVerAngle < 0 || wristVerAngle > 90) {
            Serial.println("JOINTS_OUT_OF_LIMIT");
            return;
        }

        targetBase = step_base;
        targetShoulder = step_shoulder;
        targetElbow = elbowAngle;
        targetWristVer = wristVerAngle;
        targetWristRot = step_wrist_rot;
        targetGripper = step_gripper;
        baseOnlyMode = false;
        elbowWristOnlyMode = true;
        armEnabled = true;
        Serial.println("JOINTS_OK");
        return;
    }

    if (command == "HOME") {

        Braccio.ServoMovement(
            20,
            HOME_BASE,
            HOME_SHOULDER,
            HOME_ELBOW,
            HOME_WRIST_VER,
            HOME_WRIST_ROT,
            HOME_GRIPPER
        );

        targetBase = HOME_BASE;
        targetShoulder = HOME_SHOULDER;
        targetElbow = HOME_ELBOW;
        targetWristVer = HOME_WRIST_VER;
        targetWristRot = HOME_WRIST_ROT;
        targetGripper = HOME_GRIPPER;
        baseOnlyMode = false;
        elbowWristOnlyMode = false;
        armEnabled = true;

        Serial.println("ARM HOME");
        return;
    }
    if (command == "TEST_GRIPPER") {

        gripper.write(40);
        delay(1500);

        gripper.write(50);
        delay(1500);

        gripper.write(40);

        step_gripper = 40;

        Serial.println("GRIPPER_TEST_OK");
        return;
    }
    if (command == "STOP") {
        holdCurrentPosition(true);
        Serial.println("ARM_STOPPED");
        return;
    }
    if (command == "HOLD") {
        holdCurrentPosition(false);
        Serial.println("ARM_HELD");
        return;
    }

    if (command.startsWith("BASE,")) {
        int angle = command.substring(5).toInt();
        // Keep a 10-degree margin from the servo's end stops during testing.
        if (angle < 10 || angle > 170) {
            Serial.println("BASE_OUT_OF_LIMIT");
            return;
        }
        targetBase = angle;
        baseOnlyMode = true;
        elbowWristOnlyMode = false;
        armEnabled = true;
        // Python rate-limits BASE targets. Write the base target immediately
        // instead of relying on the background stepping loop; never command
        // the shoulder, elbow, or wrist in this mode.
        step_base = angle;
        base.write(angle);
        Serial.println("BASE_OK");
        return;
    }

    if (command.startsWith("ARM,")) {
        if (!armEnabled) {
            Serial.println("ARM_DISABLED_SEND_HOME_FIRST");
            return;
        }

        command.remove(0, 4);

        int values[6];
        for (int i = 0; i < 6; i++) {
            int separator = command.indexOf(',');
            String part;

            if (i < 5) {
                if (separator < 0) {
                    Serial.println("ARM_BAD_FORMAT");
                    return;
                }
                part = command.substring(0, separator);
                command = command.substring(separator + 1);
            } else {
                part = command;
            }

            values[i] = part.toInt();
        }

        bool valid = true;

        if (values[0] < 0 || values[0] > 180) valid = false;
        if (values[1] < 15 || values[1] > 165) valid = false;
        if (values[2] < 15 || values[2] > 165) valid = false;
        if (values[3] < 15 || values[3] > 165) valid = false;
        if (values[4] < 15 || values[4] > 165) valid = false;
        if (values[5] < 10 || values[5] > 73)  valid = false;

        if (!valid) {
            Serial.println("ARM_OUT_OF_LIMIT");
            return;
        }

        targetBase = values[0];
        targetShoulder = values[1];
        targetElbow = values[2];
        targetWristVer = values[3];
        targetWristRot = values[4];
        targetGripper = values[5];
        baseOnlyMode = false;
        elbowWristOnlyMode = false;

        Serial.println("ARM_OK");  // Target accepted; motion continues in loop().
        return;
    }

    Serial.println("UNKNOWN_COMMAND");
}
