#!/bin/sh
# Builds the host simulation twice: with jaw_code_v4 and with this jaw_code_v5.2 source.
# The firmware files are copied unchanged into build/, except for one qualifier: Kinematics::
# rotationMatrix is called from a const function without being const itself. The Arduino
# compiler accepts that (-fpermissive); the PC compiler does not, so "const" is added here.
cd "$(dirname "$0")"
rm -rf build && mkdir -p build/v4 build/v5
cp ../../jaw_code_v4/main/* build/v4/
cp ../main/* build/v5/
for v in v4 v5; do
  sed -i.bak 's/void rotationMatrix(float roll, float pitch, float yaw, float R\[3\]\[3\]);/void rotationMatrix(float roll, float pitch, float yaw, float R[3][3]) const;/' build/$v/Kinematics.h
  sed -i.bak 's/^void Kinematics::rotationMatrix(float roll, float pitch, float yaw, float R\[3\]\[3\])$/void Kinematics::rotationMatrix(float roll, float pitch, float yaw, float R[3][3]) const/' build/$v/Kinematics.cpp
  c++ -std=c++17 -O2 -w -Istubs -Ibuild/$v sim.cpp -o sim_$v || exit 1
done
echo "built sim_v4 and sim_v5"
