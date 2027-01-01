#ifndef MOTOR_DRIVER_H
#define MOTOR_DRIVER_H

class MotorDriver {
public:
    MotorDriver(int pwmPin, int aPin, int bPin);
    void begin();
    void setSpeed(float speed); // speed in [-255,255]
    void setSpeedRaw(float speed); // v5: as setSpeed, without the MIN_SPEED cut-off
    void stop();
private:
    int pwmPin, aPin, bPin;
};

#endif // MOTOR_DRIVER_H