#include <Arduino.h>
#include "RobotController.h"
#include "Utils.h"
#include <CD74HC4067.h>

RobotController robotController;

// ===== v5: position-loop options (Config.h) =================================================
void printLoopConfig() {
    Serial.print("Config: friction="); Serial.print(loopConfig.friction ? 1 : 0);
    Serial.print(" ff="); Serial.print(loopConfig.feedforward ? 1 : 0);
    Serial.print(" filter="); Serial.print(loopConfig.fastFilter ? 1 : 0);
    Serial.print(" report="); Serial.print(loopConfig.reportEvery);
    Serial.print(" fric_pwm="); Serial.print(loopConfig.fricPwm, 1);
    Serial.print(" ff_gain="); Serial.print(loopConfig.ffGain, 2);
    Serial.print(" err_on="); Serial.print(loopConfig.errOn, 2);
    Serial.print(" err_off="); Serial.print(loopConfig.errOff, 2);
    Serial.print(" fw="); Serial.println(FW_VERSION);
}

// "config?" prints the settings; "config:<name>=<value>" changes one and prints them.
// A value out of range changes nothing.
void handleConfigCommand(const String& command) {
    if (command.equalsIgnoreCase("config?")) { printLoopConfig(); return; }
    int eq = command.indexOf('=');
    if (!command.startsWith("config:") || eq < 8) {
        Serial.print("Error: Invalid config command. Message received: "); Serial.println(command);
        return;
    }
    String name = command.substring(7, eq); name.trim(); name.toLowerCase();
    String valueText = command.substring(eq + 1); valueText.trim();
    float v = valueText.toFloat();
    bool isNumber = valueText.length() > 0 && (isDigit(valueText[0]) || valueText[0] == '.' || valueText[0] == '-');
    bool ok = isNumber;
    if (!ok) { /* fall through to the error below */ }
    else if (name == "friction")  { ok = (v == 0 || v == 1); if (ok) loopConfig.friction = (v == 1); }
    else if (name == "ff")        { ok = (v == 0 || v == 1); if (ok) loopConfig.feedforward = (v == 1); }
    else if (name == "filter")    { ok = (v == 0 || v == 1); if (ok) loopConfig.fastFilter = (v == 1); }
    else if (name == "report")    { ok = (v >= 0 && v <= POS_REPORT_MAX_EVERY && v == (int)v); if (ok) loopConfig.reportEvery = (int)v; }
    else if (name == "fric_pwm")  { ok = (v >= 0 && v <= 80); if (ok) loopConfig.fricPwm = v; }
    else if (name == "ff_gain")   { ok = (v >= 0 && v <= 10); if (ok) loopConfig.ffGain = v; }
    else if (name == "err_on")    { ok = (v >= 0.05f && v <= 1.0f && v > loopConfig.errOff); if (ok) loopConfig.errOn = v; }
    else if (name == "err_off")   { ok = (v >= 0.02f && v < loopConfig.errOn); if (ok) loopConfig.errOff = v; }
    else if (name == "reset")     { ok = (v == 1); if (ok) loopConfig = LoopConfig(); }
    else ok = false;
    if (!ok) {
        Serial.print("Error: Invalid config name or value out of range. Message received: "); Serial.println(command);
        return;
    }
    printLoopConfig();
}

void setup() {
    Serial.begin(9600);

    // Initialize SD card
    if (!SD.begin(SD_CS)) {
        Serial.println("Error: SD card initialization failed! Stopping execution.");
        while (true) {
            // Halt execution
        }
    }

    if(!robotController.begin()) {
        Serial.println("Error: RobotController initialization failed. Stopping execution.");
        while (true) {
            // Halt execution
        }
    }
    printLoopConfig(); // v5: firmware version and options (all off at boot)

}

void loop() {
    // Handle commands sent via Serial by gui.
    if (Serial.available()) {
        String command = Serial.readStringUntil('\n');
        command.trim();
        if (command.equalsIgnoreCase("start")) {
            Serial.println("Starting robot.");
            robotController.setState(RobotState::MOVING);
            return;
        }else if (command.equalsIgnoreCase("stop")) {
            Serial.println("Stopping robot.");
            robotController.setState(RobotState::STOP);
            return;
        }else if (command.equalsIgnoreCase("calibrate")) {
            Serial.println("Calibration state");
            robotController.setState(RobotState::CALIBRATING);
            return;
        } else if (command.equalsIgnoreCase("admittance")) {
            Serial.println("Admittance control state.");
            robotController.setState(RobotState::ADMITTANCE);
            return;
        }else if (command.equalsIgnoreCase("list_csv_files")) {
            listCSVFiles();
            return;
        }else if (command.startsWith("trajectory:")) {
            // Remove "trajectory:" and get the remaining part as filename.
            String filename = command.substring(11);
            filename.trim();
            Serial.print("Loading trajectory from file: ");
            Serial.println(filename);
            robotController.setTrajectoryFileName(filename);
            return;
        }else if (command.startsWith("set position:")) {
            // Parse the command to set a specific position
            String params = command.substring(13);
            params.trim();
            float x, y, z;
            if (sscanf(params.c_str(), "%f,%f,%f", &x, &y, &z) == 3) {
                // Update the global target pose.
                robotController.setCalibrationTargetPose({x, y, z, 0, 0, 0});
            } else {
                Serial.print("Error: Invalid parameters for set position. Message received: ");
                Serial.println(command);
            }
            return;
        }else if (command.startsWith("set origin:")) {
            // Parse the command to set a new origin
            String params = command.substring(11);
            params.trim();
            float x, y, z;
            if (sscanf(params.c_str(), "%f,%f,%f", &x, &y, &z) == 3) {
                robotController.setPlatformHomePose({x, y, z, 0, 0, 0});
                Serial.print("Origin set to: ");
                Serial.print(x); Serial.print(", ");
                Serial.print(y); Serial.print(", ");
                Serial.println(z);
            } else {
                Serial.print("Error: Invalid parameters for set origin. Message received: ");
                Serial.println(command);
            }
            return;
        } else if (command.startsWith("set fixed interval:")) {
            // Parse the command to set a new fixed interval
            String params = command.substring(19);
            params.trim();
            unsigned long interval = params.toInt();
            if (interval > 0) {
                robotController.setFixedInterval(interval);
            } else {
                Serial.print("Error: Invalid fixed interval value. Message received: ");
                Serial.println(command);
            }
            return;
        } else if (command.startsWith("config")) {
            handleConfigCommand(command); // v5: position-loop options
            return;
        } else {
            Serial.println("Unknown command. Available commands: start, stop, calibrate, list_csv_files, trajectory:<filename>, set position:<x,y,z>, set origin:<x,y,z>");
        }
    }

    robotController.update();
}