#include "Actuator.h"
#include <Arduino.h>

LoopConfig loopConfig; // v5 position-loop options, all off at boot (Config.h)

Actuator::Actuator(CD74HC4067& pot_mux, int pwmPin, int aPin, int bPin, int potPin, int actNb)
    : pot_mux(pot_mux), potPin(potPin), driver(pwmPin, aPin, bPin), minPotValue(0), maxPotValue(0), actuatorNb(actNb), targetLength(0), errorSum(0), lastError(0) {}

void Actuator::begin() {
    driver.begin();
    loadCalibration();
    std::fill(length_data_buffer, length_data_buffer + ACT_LPF_N, (float)ACTUATOR_MIN_LENGTH); // Initialize the buffer to zero
}

void Actuator::loadCalibration() {
    // Build filename e.g., "/robotics_jaw/cal_act1.txt" for actuator 1.
    String filename = String(SD_ROOT) + "cal_act" + String(actuatorNb) + ".txt";
    if (SD.exists(filename.c_str())) {
        File calFile = SD.open(filename.c_str(), FILE_READ);
        if (calFile) {
            // Read the first two lines: the first line for min and the second for max.
            // TODO: now that we calibrate min at each boot, we can remove the first line.
            String minLine = calFile.readStringUntil('\n');
            String maxLine = calFile.readStringUntil('\n');
            minPotValue = minLine.toInt();
            maxPotValue = maxLine.toInt();
            Serial.print("Actuator ");
            Serial.print(actuatorNb);
            Serial.println(" calibration loaded:");
            Serial.print("Min: ");
            Serial.println(minPotValue);
            Serial.print("Max: ");
            Serial.println(maxPotValue);
            calFile.close();
        } else {
            Serial.print("Actuator ");
            Serial.print(actuatorNb);
            Serial.println(" calibration file exists but failed to open.");
        }
    } else {
        Serial.print("Error: Actuator ");
        Serial.print(actuatorNb);
        Serial.println(" calibration file not found.");
        // TODO: Handle the case where the calibration file does not exist.
    }
}

void Actuator::saveCalibration() {
    // Build filename e.g., "/robotics_jaw/cal_act1.txt" for actuator 1.
    String filename = String(SD_ROOT) + "cal_act" + String(actuatorNb) + ".txt";
    // Remove the file first if it exists to ensure a fresh write.
    if(SD.exists(filename.c_str())) {
        SD.remove(filename.c_str());
    }
    File calFile = SD.open(filename.c_str(), FILE_WRITE);
    if (calFile) {
        calFile.println(minPotValue);
        calFile.println(maxPotValue);
        calFile.close();
        Serial.print("Calibration saved for Actuator ");
        Serial.println(actuatorNb);
    } else {
        Serial.print("Error: Could not open calibration file for Actuator ");
        Serial.println(actuatorNb);
    }
}

float Actuator::getLength(bool verbose) {
    // Read the potentiometer value and store it in the buffer
    pot_mux.channel(potPin); // Select the correct channel for this actuator
    int raw = analogRead(POT_MUX_SIG);

    float length = mapFloat(raw, minPotValue, maxPotValue, (float)ACTUATOR_MIN_LENGTH, (float)ACTUATOR_MAX_LENGTH);

    if (loopConfig.fastFilter) {
        // v5 "filter=1": several readings per update (the one above, taken right after the
        // channel change, is left out), so the mean is finer than one ADC step and a short
        // window is enough.
        long rawSum = 0;
        for (int i = 0; i < ACT_OVERSAMPLE_FAST; i++) rawSum += analogRead(POT_MUX_SIG);
        float rawMean = (float)rawSum / ACT_OVERSAMPLE_FAST;
        raw = (int)(rawMean + 0.5f);
        length = (rawMean - minPotValue) * ((float)ACTUATOR_MAX_LENGTH - (float)ACTUATOR_MIN_LENGTH)
                 / (float)(maxPotValue - minPotValue) + (float)ACTUATOR_MIN_LENGTH;
    }

    // Apply low pass filter to smooth the reading
    length_data_buffer[buffer_index] = length;
    buffer_index = (buffer_index + 1) % ACT_LPF_N; // Circular buffer index

    // Calculate the average of the last ACT_LPF_N readings if the buffer is full
    float sum = 0;
    for(int i = 0; i < ACT_LPF_N; i++) {
        sum += length_data_buffer[i];
    }
    float filtered_length = sum / ACT_LPF_N;

    if (loopConfig.fastFilter) {
        // mean of the last ACT_LPF_N_FAST updates only (the buffer always holds the last ACT_LPF_N)
        sum = 0;
        for (int j = 1; j <= ACT_LPF_N_FAST; j++) {
            sum += length_data_buffer[(buffer_index - j + ACT_LPF_N) % ACT_LPF_N];
        }
        filtered_length = sum / ACT_LPF_N_FAST;
    }

    if(verbose) {
        Serial.print("Debug Actuator "); Serial.print(actuatorNb);
        Serial.print(" raw pot value: "); Serial.print(raw);
        Serial.print(", length: "); Serial.print(length);
        Serial.print(", filtered length: "); Serial.print(filtered_length);
        Serial.print(" time: "); Serial.println(millis());
    }
    
    return filtered_length;
}

int Actuator::getRaw() {
    pot_mux.channel(potPin); // Select the correct channel for this actuator
    return analogRead(POT_MUX_SIG);
}

void Actuator::setTargetLength(float length, unsigned long stampMs) {
    float newTarget = constrain(length, ACTUATOR_MIN_LENGTH, ACTUATOR_MAX_LENGTH);
    // v5: commanded speed, from two targets that follow each other closely (a stream, as the
    // PC controllers and the trajectory player send). A target that arrives alone is a step:
    // its speed is taken as zero, so a jump of the pose never produces a feed-forward kick.
    if (fabsf(newTarget - targetLength) > 0.0005f) {
        unsigned long now = millis();
        if (stampMs != 0 && stampMs <= now && stampMs >= lastTargetChangeMs) now = stampMs; // when it was commanded
        unsigned long dt = now - lastTargetChangeMs;
        if (dt > 0 && dt <= FF_STREAM_MS) {
            float v = (newTarget - targetLength) / (dt / 1000.0f);
            // v5.1: faster than the actuator, or a sudden change of speed = a step, not a speed
            bool step = fabsf(v) > FF_MAX_SPEED_MMS || fabsf(v - lastCmdVel) > FF_MAX_JUMP_MMS;
            targetVelRaw = step ? 0 : v;
            lastCmdVel = v;
        } else {
            targetVelRaw = 0;
            lastCmdVel = 0;
        }
        lastTargetDtMs = min(dt, 1000UL);
        lastTargetChangeMs = now;
    }
    targetLength = newTarget;
}

bool Actuator::update(bool verbose) {
    float current = getLength(false);
    // if(current < ACTUATOR_MIN_LENGTH || current > ACTUATOR_MAX_LENGTH) {
    //     driver.setSpeed(0);
    //     Serial.print("Error: Actuator "); Serial.print(actuatorNb); Serial.println(" out of bounds.");
    //     Serial.print("Current length: "); Serial.println(current);
    //     Serial.print("Target length: "); Serial.println(targetLength);
    //     Serial.print("Min length: "); Serial.println(ACTUATOR_MIN_LENGTH);
    //     return false;
    // }
    float error = targetLength - current;
    errorSum += error * (PLATFORM_UPDATE_INTERVAL / 1000.0f);
    errorSum = constrain(errorSum, -MAX_INTEGRAL, MAX_INTEGRAL); // Prevent integral windup
    float dError = (error - lastError) / (PLATFORM_UPDATE_INTERVAL / 1000.0f);
    float output = ACT_KP * error + ACT_KI * errorSum + ACT_KD * dError;

    // ---- v5 options. With all of them off, the next block is skipped and the line after it,
    // driver.setSpeed(output), is the jaw_code_v4 loop. ----
    // Commanded speed: zero once the stream has stopped (2.5 target intervals, at least 60 ms).
    unsigned long sinceTarget = millis() - lastTargetChangeMs;
    unsigned long streamTimeout = max(60UL, (lastTargetDtMs * 5UL) / 2UL);
    if (sinceTarget > streamTimeout) targetVelRaw = 0;
    targetVel += (targetVelRaw - targetVel) * min(1.0f, (PLATFORM_UPDATE_INTERVAL / 1000.0f) / FF_FILTER_S);

    if (loopConfig.feedforward) {
        output += constrain(loopConfig.ffGain * targetVel, -FF_MAX_PWM, FF_MAX_PWM);
    }
    if (loopConfig.friction) {
        float absError = fabsf(error);
        if (fabsf(targetVel) > TARGET_MOVING_MMS) {
            // Moving target: never held. The push follows the loop's own output and grows
            // smoothly from zero, so it cannot chatter when that output is near zero.
            holding = false; wakeCount = 0; moveSign = 0; pushLevel = 1.0f;
            output += loopConfig.fricPwm * constrain(output / FRIC_SAT_PWM, -1.0f, 1.0f);
        } else {
            // Still target: two states. HOLD = motor off, left only when the error is outside
            // err_on on two updates in a row (one noisy reading is not enough). MOVE = full push
            // towards the target, ended as soon as the error is inside err_off or has changed sign.
            if (holding) {
                wakeCount = (absError > loopConfig.errOn) ? wakeCount + 1 : 0;
                if (wakeCount >= 2) { holding = false; wakeCount = 0; moveSign = (error > 0) ? 1 : -1; }
            } else {
                if (moveSign == 0) moveSign = (error > 0) ? 1 : -1;
                if (absError < loopConfig.errOff || ((error > 0) ? 1 : -1) != moveSign) holding = true;
            }
            // v5.2: the power is ramped in and out over FRIC_RAMP_S, so the motor is not switched in one step
            if (!holding) lastSign = moveSign;
            float stepLevel = (PLATFORM_UPDATE_INTERVAL / 1000.0f) / FRIC_RAMP_S;
            pushLevel = constrain(pushLevel + (holding ? -stepLevel : stepLevel), 0.0f, 1.0f);
            if (holding) moveSign = 0;
            output = pushLevel * (output + loopConfig.fricPwm * lastSign);
        }
        output = constrain(output, -255.0f, 255.0f);
        driver.setSpeedRaw(output);
        lastPwm = (int)output;
    } else {
        driver.setSpeed(output);
        lastPwm = fabsf(output) < MIN_SPEED ? 0 : (int)constrain(output, -255.0f, 255.0f);
    }
    lastLength = current;
    lastError = error;
    if (verbose) {
        Serial.print("Actuator "); Serial.print(actuatorNb); 
        Serial.print(" target speed: "); Serial.print((int)min(abs(output), 255.0f));
        Serial.print(", target length: "); Serial.print(targetLength);
        Serial.print(", current length: "); Serial.print(current);
        Serial.print(", time: "); Serial.println(millis());
    }
    return true;
}

void Actuator::stop() {
    driver.setSpeed(0);
}

void Actuator::setSpeed(int speed) {
    driver.setSpeed(speed);
}

void Actuator::setMin(int min) {
    minPotValue = min;
}

void Actuator::setMax(int max) {
    maxPotValue = max;
}