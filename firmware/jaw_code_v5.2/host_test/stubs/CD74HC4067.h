#pragma once
void sim_mux_channel(int s0, int ch);
class CD74HC4067 { public: int s0; CD74HC4067(int a, int, int, int) : s0(a) {} void channel(int ch) { sim_mux_channel(s0, ch); } };
