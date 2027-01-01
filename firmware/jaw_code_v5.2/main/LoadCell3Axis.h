#ifndef LOAD_CELL_3_AXIS_H
#define LOAD_CELL_3_AXIS_H
#include <Arduino.h>
#include <CD74HC4067.h>
#include "Config.h"

#define TARE_DELAY 500 // Delay for tare operation in milliseconds

// v5: the reading buffers hold 10-bit ADC values (0..1023). In jaw_code_v4 they were uint8_t,
// so a reading above 255 -- about 125 N on one axis of one cell, tare offset included --
// wrapped around to a small value: the force then read ~125 N too low and the FORCE_THRESHOLD
// stop could be missed. Below 255 counts the two versions give the same numbers.
#define LC_WIDE_BUFFER 1   // 0 restores the jaw_code_v4 buffers
#if LC_WIDE_BUFFER
typedef uint16_t lc_raw_t;
#else
typedef uint8_t lc_raw_t;
#endif
//--------------------------------------------------------------------
// Simple vector container for a 3‑axis force reading (raw ADC counts
// or physical units if you apply scaling in user code).
//--------------------------------------------------------------------
struct ForceVector {
  float x;
  float y;
  float z;
};

class LoadCell3Axis {
public:
    LoadCell3Axis(CD74HC4067& lc_mux, int muxPinX, int muxPinY, int muxPinZ);
    
    // Initialize the load cell
    void update();
    
    // Read the force vector from the load cell
    ForceVector readForce();
    
    // Get the force vector
    ForceVector getForce() const;

    // Get raw data from the load cell for debug
    inline lc_raw_t getXRawData() const { return _xDataBuffer[_bufferIndex]; }
    inline lc_raw_t getYRawData() const { return _yDataBuffer[_bufferIndex]; }
    inline lc_raw_t getZRawData() const { return _zDataBuffer[_bufferIndex]; }

    // Tare the load cell
    void tare();

private:
  CD74HC4067 lc_mux; // Multiplexer for load cell
  uint8_t  _chX, _chY, _chZ;
  lc_raw_t _xDataBuffer[LC_SAMPLES] = {0};
  lc_raw_t _yDataBuffer[LC_SAMPLES] = {0};
  lc_raw_t _zDataBuffer[LC_SAMPLES] = {0};
  uint8_t  _bufferIndex = 0;
  ForceVector _force{0, 0, 0};
  ForceVector _forceTare{0, 0, 0}; // Tare values for each axis
  
};

#endif // LOAD_CELL_3_AXIS_H