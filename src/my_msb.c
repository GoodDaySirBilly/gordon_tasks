#include "my_msb.h"

union DoubleAsLong {
    double d;
    unsigned long long l;
};

int find_msb_double(unsigned x) {
    if (x == 0) return -1; 
    
    union DoubleAsLong repr;
    repr.d = (double)x;
    unsigned long long exponent = (repr.l >> 52) & 0x7FF;
    
    return (int)exponent - 1023;
}
