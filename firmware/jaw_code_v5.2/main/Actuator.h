#ifndef ACTUATOR_H
#define ACTUATOR_H

#include "MotorDriver.h"
#include "Utils.h"
#include "Config.h"
#include <SPI.h>
#include <SD.h>
#include <CD74HC4067.h>


class Actuator {
public:
    Actuator(CD74HC4067& pot_mux, int pwmPin, int aPin, int bPin, int potPin, int actNb);
    void begin();
    void loadCalibration();
    void saveCalibration();
    void setTargetLength(float length, unsigned long stampMs = 0); // v5: stampMs = when this target was commanded (0: now)
    bool update(bool verbose = false);
    float getLength(bool verbose = false);
    int getRaw();
    void stop();
    void setSpeed(int speed);
    void setMin(int min);
    void setMax(int max);
    inline int getMin(){ return minPotValue; }
    inline int getMax(){ return maxPotValue; }
    // v5: what the last update() measured and sent, for the position report
    inline float getLastLength() const { return lastLength; }
    inline float getTargetLength() const { return targetLength; }
    inline int   getLastPwm() const { return lastPwm; }
    int potPin;
private:
    // v5 state (unused while every option is off)
    float lastLength = (float)ACTUATOR_MIN_LENGTH; // filtered length of the last update
    int   lastPwm = 0;                 // signed PWM of the last update, after every option
    float targetVelRaw = 0;            // mm/s: commanded speed from the last two targets
    float targetVel = 0;               // mm/s: the same, smoothed
    float lastCmdVel = 0;              // mm/s: speed of the last pair of targets, before the step test (v5.1)
    unsigned long lastTargetChangeMs = 0;
    unsigned long lastTargetDtMs = 0;  // time between the last two targets
    bool  holding = false;             // still target reached: motor off (friction compensation)
    int   wakeCount = 0;               // updates in a row with the error outside err_on while holding
    int   moveSign = 0;                // direction of the push while approaching a still target
    float pushLevel = 0;               // 0..1: how much of the still-target power is applied (ramped, v5.2)
    int   lastSign = 1;                // direction of the last approach, kept while the power ramps out
    CD74HC4067 pot_mux;
    MotorDriver driver;
    int minPotValue;
    int maxPotValue;
    int actuatorNb;
    float targetLength;
    float errorSum;
    float lastError;
    float length_data_buffer[ACT_LPF_N]; // Buffer for the last 10 readings
    int buffer_index = 0; // Index for the next reading to be added to the buffer
};

#endif // ACTUATOR_H